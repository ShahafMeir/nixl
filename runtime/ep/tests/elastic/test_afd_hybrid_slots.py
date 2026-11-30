# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-slot compact BF16 AFD on two distinct four-GPU NVLink domains.

On each of two nodes with four visible GPUs, run from runtime/ep:
    torchrun --nnodes=2 --nproc-per-node=4 --node-rank=NODE_RANK \
        --master-addr=HOST --master-port=8361 tests/elastic/test_afd_hybrid_slots.py
"""

import os

import torch
import torch.distributed as dist

from nixl.runtime import ep  # type: ignore[attr-defined]

HIDDEN, TOPK, EXPERTS = 7168, 3, 4
ATTENTION, FFN = (0, 1, 2, 4, 5), (3, 6, 7)  # AAAF | AAFF
EXTENTS = (8, 6)
CASES = ((-1, -1, -1), (0, 1, 7), (1, 0, 6))
REPLAYS = 3


def routes(source, lane, n, step, device):
    row = torch.arange(n, device=device)
    expert = (row + source + lane + step) % 2
    if source < 4:
        # FFN ranks 6 and 7 have different slot strides in the same domain.
        return torch.stack((expert, EXPERTS + expert, 2 * EXPERTS + 2 + expert), 1)
    home = 1 + (row + lane + step) % 2
    # Both remote selections share the same compact row on FFN rank 3.
    return torch.stack((home * EXPERTS + expert, expert, 2 + expert), 1)


def payload(source, lane, n, step, device):
    row = torch.arange(n, device=device)[:, None]
    col = torch.arange(HIDDEN, device=device)[None, :]
    values = 1 + 8 * ATTENTION.index(source) + row + col % 3 + step
    return (values if lane == 0 else -values).bfloat16()


def reference(x, ids):
    """Apply one contribution per logical expert in source token order."""
    result = torch.zeros_like(x, dtype=torch.float32)
    for expert in ids.unbind(1):
        result += x.float() + expert[:, None]
    return result.bfloat16()


def expected_counts(n, lane, step):
    owners = [routes(r, lane, n, step, "cpu") // EXPERTS for r in ATTENTION]
    return tuple(
        sum(int((ids == worker).any(dim=1).sum()) for ids in owners)
        for worker in range(len(FFN))
    )


def run_case(buf, rank, group, device, expert_stream, case, serialized):
    empty, delayed_lane, delayed_worker = case
    attention = rank in ATTENTION
    worker = None if attention else FFN.index(rank)
    slots = buf.num_slots
    sizes = [0 if empty == lane else n for lane, n in enumerate(EXTENTS)]
    counts = [expected_counts(n, lane, 0) for lane, n in enumerate(sizes)]
    if attention:
        inputs = [
            (
                torch.empty((n, HIDDEN), dtype=torch.bfloat16, device=device),
                torch.empty((n, TOPK), dtype=ep.topk_idx_t, device=device),
            )
            for n in sizes
        ]

    def update(step):
        if attention:
            for lane, ((x, ids), n) in enumerate(zip(inputs, sizes, strict=True)):
                x.copy_(payload(rank, lane, n, step, device))
                ids.copy_(routes(rank, lane, n, step, device))
        # Receive counts stay fixed across route changes, including the empty lane.
        assert counts == [
            expected_counts(n, lane, step) for lane, n in enumerate(sizes)
        ]
        torch.cuda.synchronize()
        dist.barrier(group=group)

    def exchange():
        pending, outputs, received_counts = [], [], []
        stream = torch.cuda.current_stream()

        def finish(item):
            if attention:
                output, done = item
                if done.event is not None:
                    done.current_stream_wait()
                outputs.append(output)
            else:
                reply, handle, ready = item
                stream.wait_event(ready)
                buf.combine_send(reply, handle)
                reply.record_stream(stream)

        for lane in range(2):
            slot = lane if slots == 2 else 0
            if attention:
                handle, _ = buf.dispatch_send(
                    *inputs[lane], slot=slot, num_max_tokens_per_rank=EXTENTS[lane]
                )
                out, _, done = buf.combine_recv(handle)
                item = out, done
            else:
                rows, ids, _, handle, _ = buf.dispatch_recv(
                    slot=slot, do_cpu_sync=False, num_max_tokens_per_rank=EXTENTS[lane]
                )
                assert len(rows) == len(ATTENTION) * EXTENTS[lane]
                received_counts.append(handle.num_recv_tokens_device)
                n = counts[lane][worker]
                expert_stream.wait_stream(stream)
                with torch.cuda.stream(expert_stream):
                    if lane == delayed_lane and rank == delayed_worker:
                        torch.cuda._sleep(100000)
                    reply = torch.full_like(rows, float("nan"))
                    valid = ids[:n] >= 0
                    global_ids = ids[:n] + worker * EXPERTS
                    reply[:n] = (
                        rows[:n].float() * valid.sum(1, keepdim=True)
                        + global_ids.masked_fill(~valid, 0).sum(1, keepdim=True)
                    ).bfloat16()
                    rows.record_stream(expert_stream)
                    ids.record_stream(expert_stream)
                    item = reply, handle, expert_stream.record_event()
            if slots == 2:
                pending.append(item)
            else:
                finish(item)
        for item in pending:
            finish(item)
        return outputs, received_counts

    def check(result, step):
        outputs, received_counts = result
        if not attention:
            assert [int(count.item()) for count in received_counts] == [
                count[worker] for count in counts
            ]
            return
        for lane, (actual, (x, ids)) in enumerate(zip(outputs, inputs, strict=True)):
            torch.testing.assert_close(actual, reference(x, ids), rtol=0, atol=0)
            if slots == 1:
                serialized[case, step, lane] = actual.cpu()
            else:
                torch.testing.assert_close(
                    actual.cpu(), serialized[case, step, lane], rtol=0, atol=0
                )

    for step in range(REPLAYS):
        update(step)
        check(exchange(), step)
    if slots == 2:
        update(REPLAYS - 1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = exchange()
        for step in range(REPLAYS):
            update(step)
            graph.replay()
            check(captured, step)
    torch.cuda.synchronize()
    dist.barrier(group=group)


@torch.inference_mode()
def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    assert (int(os.environ["LOCAL_WORLD_SIZE"]), world) == (4, 8)
    group = dist.new_group(list(range(world)))
    expert_stream = torch.cuda.Stream()
    serialized = {}

    for slots in (1, 2):
        buf = ep.ElasticBuffer(
            group=group,
            role=ep.AFDRole.ATTENTION if rank in ATTENTION else ep.AFDRole.FFN,
            num_slots=slots,
            num_max_tokens_per_rank=max(EXTENTS),
            hidden=HIDDEN,
            num_topk=TOPK,
            num_experts_per_rank=EXPERTS,
            explicitly_destroy=True,
        )
        topology = (buf.get_topology()[0], *buf.get_topology_ranks())
        assert topology == ("hybrid", 2, 4), topology
        sizes = [None] * world
        dist.all_gather_object(sizes, buf.num_bytes, group=group)
        # No Attention rank occupies position 3. Its FFNs must use smaller worker strides.
        assert sizes[3] == sizes[7] < sizes[6], (slots, sizes)

        # Restore two nonempty batches after each slot has been reused while empty.
        for case in (*CASES, CASES[0]):
            run_case(buf, rank, group, device, expert_stream, case, serialized)
        buf.destroy()
    if rank == 0:
        print(
            "AFD hybrid AAAF | AAFF serialized, two-slot eager and replay passed",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
