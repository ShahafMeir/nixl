# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-slot hybrid AFD compact BF16 smoke on two or three NVLink domains.

On one node per domain, with four visible GPUs on each node, run:
    torchrun --nnodes=DOMAINS --nproc-per-node=4 --node-rank=NODE_RANK \
        --master-addr=HOST --master-port=8361 tests/elastic/test_afd_hybrid.py
"""

import os
from unittest import TestCase

import torch
import torch.distributed as dist

from nixl.runtime import ep  # type: ignore[attr-defined]

HIDDEN = 7168
TOPK = 3
EXPERTS_PER_FFN = 4
BUCKET = 8


def source_inputs(source, targets, cpu_sync, device):
    count = min(2 + source, BUCKET) if cpu_sync or source == 0 else 0
    channels = torch.arange(HIDDEN, dtype=torch.int32, device=device) % 4
    rows = torch.arange(count, dtype=torch.int32, device=device)
    x = (1 + 8 * source + rows[:, None] + channels).bfloat16()
    first, second = (index * EXPERTS_PER_FFN for index in targets)
    ids = torch.stack(
        (first + rows % 2, second + 2 + rows % 2, first + rows % 2 + 2), dim=1
    )
    return x, ids.to(ep.topk_idx_t)


def worker_targets(source, ffn, width):
    local = [i for i, worker in enumerate(ffn) if worker // width == source // width]
    remote = [i for i, worker in enumerate(ffn) if worker // width != source // width]
    if local:
        return local[source % len(local)], remote[source % len(remote)]
    # If two remote domains own experts, each token reaches both domains.
    first_domain = ffn[remote[0]] // width
    first = [i for i in remote if ffn[i] // width == first_domain]
    second = [i for i in remote if ffn[i] // width != first_domain]
    if second:
        return first[source % len(first)], second[source % len(second)]
    return remote[source % len(remote)], remote[(source + 1) % len(remote)]


def check_exchange(buf, rank, attention, ffn, width, cpu_sync, device):
    inputs = [
        source_inputs(i, worker_targets(source, ffn, width), cpu_sync, device)
        for i, source in enumerate(attention)
    ]
    if rank in attention:
        x, routes = inputs[attention.index(rank)]
        handle, _ = buf.dispatch_send(x, routes)
        actual, _, event = buf.combine_recv(handle)
        if event.event is not None:
            event.current_stream_wait()
        # Each expert contributes its source activation plus its logical expert ID.
        expected = (TOPK * x.float() + routes.sum(dim=1, keepdim=True)).bfloat16()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return

    expected_rows, expected_ids = [], []
    for x, routes in inputs:
        local = routes // EXPERTS_PER_FFN == ffn.index(rank)
        keep = local.any(dim=1)
        expected_rows.append(x[keep])
        expected_ids.append((routes % EXPERTS_PER_FFN).masked_fill(~local, -1)[keep])
    expected_x = torch.cat(expected_rows)
    expected_idx = torch.cat(expected_ids)
    count = len(expected_x)

    received, ids, _, handle, event = buf.dispatch_recv(do_cpu_sync=cpu_sync)
    if event.event is not None:
        event.current_stream_wait()
    assert handle.recv_count_is_exact == cpu_sync
    assert received.shape == (count if cpu_sync else len(attention) * BUCKET, HIDDEN)
    assert ids.shape == (len(received), TOPK)

    # Per-worker BF16 reduction, with a poisoned tail for the device-count path.
    valid = ids[:count] >= 0
    local_ids = ids[:count] + ffn.index(rank) * EXPERTS_PER_FFN
    replies = torch.full_like(received, float("nan"))
    replies[:count] = (
        received[:count].float() * valid.sum(dim=1, keepdim=True)
        + local_ids.masked_fill(~valid, 0).sum(dim=1, keepdim=True)
    ).bfloat16()
    buf.combine_send(replies, handle)

    # Arrival order may vary across sources and across the NVLink and RDMA paths.
    order = received[:count, 0].argsort()
    torch.testing.assert_close(received[:count][order], expected_x, rtol=0, atol=0)
    torch.testing.assert_close(ids[:count][order], expected_idx, rtol=0, atol=0)
    assert handle.num_recv_tokens_device.item() == count
    if cpu_sync:
        assert handle.num_recv_tokens_per_expert_list == [
            (expected_idx == i).sum().item() for i in range(EXPERTS_PER_FFN)
        ]
    else:
        assert not handle.num_recv_tokens_per_expert_list


@torch.inference_mode()
def main():
    width = int(os.environ["LOCAL_WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    assert (width >= 2 and world == 2 * width) or (width, world) == (4, 12), (
        world,
        width,
    )
    domains = world // width
    group = dist.new_group(list(range(world)))
    config = dict(
        group=group,
        num_max_tokens_per_rank=BUCKET,
        hidden=HIDDEN,
        num_topk=TOPK,
        num_experts_per_rank=EXPERTS_PER_FFN,
        explicitly_destroy=True,
    )
    role = ep.AFDRole.ATTENTION if rank % width == 0 else ep.AFDRole.FFN
    sizing = dict(
        group=group,
        max_num_scaleout_ranks=domains,
        max_num_scaleup_ranks=width,
        num_max_tokens_per_rank=BUCKET,
        num_topk=TOPK,
    )
    full_size = ep.ElasticBuffer.get_buffer_size_hint(**sizing, hidden=HIDDEN)
    assert (
        ep.ElasticBuffer.get_buffer_size_hint(**sizing, role=role, hidden=HIDDEN)
        == full_size
    )
    with TestCase().assertRaisesRegex(RuntimeError, "Invalid AFD hidden size"):
        ep.ElasticBuffer.get_buffer_size_hint(
            **sizing, role=role, hidden=HIDDEN + 128, use_fp8_dispatch=True
        )
    placements = [("dedicated", tuple(range(width)))]
    if domains == 3:
        placements = [
            ("AAAA|AAAF|FFFF", tuple(range(7))),
            ("AAAA|AAAA|FFFF", tuple(range(8))),
        ]
    elif width == 4:
        placements = [
            ("AAAF|AAFF", (0, 1, 2, 4, 5)),
            ("AAAF|AAAF", (0, 1, 2, 4, 5, 6)),
            *placements,
        ]
    else:
        placements.insert(0, ("mixed", (0, width)))
    # Attention position zero in the second domain relays even when it sends no local tokens.
    for placement, attention in placements:
        ffn = tuple(peer for peer in range(world) if peer not in attention)
        role = ep.AFDRole.ATTENTION if rank in attention else ep.AFDRole.FFN
        buf = ep.ElasticBuffer(**config, role=role)
        mode, _ = buf.get_topology()
        topology = (mode, *buf.get_topology_ranks())
        assert topology == ("hybrid", domains, width), topology

        for cpu_sync in (True, False):
            check_exchange(buf, rank, attention, ffn, width, cpu_sync, device)
            torch.cuda.synchronize()
            dist.barrier(group=group)
            if rank == 0:
                print(
                    f"AFD hybrid {domains}x{width} compact BF16 {placement} {cpu_sync=} passed",
                    flush=True,
                )
        buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
