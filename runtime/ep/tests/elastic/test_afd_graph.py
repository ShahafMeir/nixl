# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay a fixed ordinary-copy AFD decode graph with changing contents and routes."""

import argparse
import os
import statistics

import torch
import torch.distributed as dist
from test_afd_plugin import ALIGNMENT, HIDDEN, inputs

from nixl.runtime import ep  # type: ignore[attr-defined]
from nixl.runtime.ep.utils.envs import init_dist

CAPACITY = 4
EXPERTS_PER_FFN = 2
TOP_K = 3


def run_case(buf, rank, fp8, expand, bucket):
    x, scale, ids, weights = inputs(bucket, fp8)
    base_x = x.clone()
    routes = ids.clone()
    base_sf = scale.clone() if fp8 else None
    base_weights = weights.clone()
    source = rank == 1
    alignment = ALIGNMENT if expand else 1
    options = {
        "num_max_tokens_per_rank": bucket,
        "do_expand": expand,
        "expert_alignment": alignment,
    }

    def forward():
        if source:
            payload = (x, scale) if fp8 else x
            handle, _ = buf.dispatch_send(payload, ids, weights, **options)
            return buf.combine_recv(handle)[0]
        payload, local_ids, w, handle, _ = buf.dispatch_recv(
            with_weights=True, do_cpu_sync=False, **options
        )
        compact_capacity = bucket if expand else CAPACITY
        row_capacity = compact_capacity
        if expand:
            max_rows = bucket * min(TOP_K, EXPERTS_PER_FFN)
            max_rows += (alignment - 1) * EXPERTS_PER_FFN
            row_capacity = (max_rows + alignment - 1) // alignment * alignment
        assert handle.num_recv_tokens == compact_capacity
        assert handle.recv_src_metadata.shape == (compact_capacity, TOP_K + 2)
        assert w.shape == ((row_capacity,) if expand else (row_capacity, TOP_K))
        if fp8:
            data, sf = payload
            assert sf.shape == (row_capacity, HIDDEN // 128)
            rows = data.float() * sf.repeat_interleave(128, 1)
        else:
            rows = payload.float()
        assert rows.shape == (row_capacity, HIDDEN)
        index = torch.arange(len(rows))
        offset = 0 if rank == 0 else 2
        if expand:
            reply = torch.full_like(rows, float("nan"))
            ends = handle.psum_num_recv_tokens_per_expert
            for expert in range(2):
                start = (
                    ends[expert] - handle.num_unaligned_recv_tokens_per_expert[expert]
                )
                select = ((index >= start) & (index < ends[expert]))[:, None]
                reply = torch.where(
                    select, (rows + offset + expert + 1) * w[:, None], reply
                )
        else:
            reply = torch.zeros_like(rows)
            for slot in range(3):
                expert = local_ids[:, slot, None]
                reply += torch.where(
                    expert >= 0, (rows + offset + expert + 1) * w[:, slot, None], 0
                )
            reply.masked_fill_(
                index[:, None] >= handle.num_recv_tokens_device, float("nan")
            )
        buf.combine_send(reply.bfloat16(), handle)
        return handle.num_recv_tokens_device

    def check(actual):
        if source:
            values = x.float()
            if fp8:
                values *= scale.repeat_interleave(128, 1)
            expected = torch.zeros_like(values)
            for slot in range(3):
                expert = ids[:, slot, None]
                expected += torch.where(
                    expert >= 0, (values + expert + 1) * weights[:, slot, None], 0
                )
            torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)
        else:
            lo = 0 if rank == 0 else 2
            expected = ((ids >= lo) & (ids < lo + 2)).any(dim=1).sum()
            assert actual.item() == expected.item()

    for _ in range(2):
        check(forward())
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = forward()
    dist.barrier()
    samples = {"eager": [], "graph": []}
    for phase in range(5):
        ids.copy_(routes)
        if phase in (0, 3):
            ids.fill_(-1)
        elif phase == 2:
            ids.copy_((routes + 1) % 4)
            ids[0].fill_(-1)
        x.copy_((base_x.float() + phase).to(x.dtype))
        weights.copy_(base_weights.roll(phase, 1))
        if fp8:
            scale.copy_(base_sf + phase)
        for mode, durations in samples.items():
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            dist.barrier()
            start.record()
            if mode == "eager":
                actual = forward()
            else:
                graph.replay()
                actual = output
            end.record()
            end.synchronize()
            check(actual)
            elapsed = torch.tensor(start.elapsed_time(end) * 1000, dtype=torch.float32)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            durations.append(elapsed.item())
    if source:
        print(
            f"AFD graph fp8={fp8} expanded={expand} bucket={bucket} rank-max median us "
            f"eager={statistics.median(samples['eager']):.2f} "
            f"replay={statistics.median(samples['graph']):.2f}",
            flush=True,
        )


def run(rank):
    _, _, group = init_dist(rank, 3)
    for fp8 in (False, True):
        buf = ep.ElasticBuffer(
            group=group,
            role=ep.AFDRole.ATTENTION if rank == 1 else ep.AFDRole.FFN,
            use_fp8_dispatch=fp8,
            num_max_tokens_per_rank=CAPACITY,
            hidden=HIDDEN,
            num_topk=TOP_K,
            num_experts_per_rank=EXPERTS_PER_FFN,
            explicitly_destroy=True,
        )
        for expand in (False, True):
            for bucket in (1, CAPACITY):
                run_case(buf, rank, fp8, expand, bucket)
        dist.barrier()
        buf.destroy()
    dist.destroy_process_group()


def check_bucket_rejected(buf, bucket, options):
    try:
        buf.dispatch_recv(do_cpu_sync=False, num_max_tokens_per_rank=bucket, **options)
        torch.cuda.synchronize()
    except RuntimeError as error:
        if not any(
            message in str(error).lower()
            for message in (
                "launch failure",
                "illegal instruction",
                "device-side assert",
            )
        ):
            raise
        print("AFD rejected the undersized FFN receive bucket", flush=True)
    else:
        raise AssertionError("Expanded AFD receive accepted rows beyond the bucket")


def run_over_bucket(rank, finished):
    _, _, group = init_dist(rank, 2)
    source = rank == 0
    buf = ep.ElasticBuffer(
        group=group,
        role=ep.AFDRole.ATTENTION if source else ep.AFDRole.FFN,
        num_max_tokens_per_rank=CAPACITY,
        hidden=HIDDEN,
        num_topk=1,
        num_experts_per_rank=1,
        explicitly_destroy=True,
    )
    x = torch.ones((2, HIDDEN))
    routes = torch.zeros((2, 1), dtype=ep.topk_idx_t)
    opts = {"do_expand": True, "expert_alignment": 1}
    if source:
        handle, _ = buf.dispatch_send(x, routes, num_max_tokens_per_rank=2, **opts)
        buf.combine_recv(handle)
    else:
        rows, _, _, handle, _ = buf.dispatch_recv(
            do_cpu_sync=False, num_max_tokens_per_rank=2, **opts
        )
        buf.combine_send(rows, handle)
    torch.cuda.synchronize()
    dist.barrier(group=group)

    if source:
        buf.dispatch_send(x, routes, num_max_tokens_per_rank=2, **opts)
        torch.cuda.synchronize()
    else:
        check_bucket_rejected(buf, 1, opts)
    finished.wait()
    # A CUDA trap poisons the context. Leave both child processes without collective teardown.
    os._exit(0)


def run_sender_bucket(rank, finished):
    _, _, group = init_dist(rank, 3)
    source = rank != 1
    count = 3 if rank == 2 else 1
    routes = torch.zeros((count, 1), dtype=ep.topk_idx_t)
    if rank == 2:
        routes[-1] = -1
    x = (torch.arange(count, dtype=torch.bfloat16) + 4 * rank + 1)[:, None]
    x = x.expand(-1, HIDDEN).contiguous()
    opts = {"do_expand": True, "expert_alignment": 1}

    for fp8 in (False,) if finished is not None else (False, True):
        buf = ep.ElasticBuffer(
            group=group,
            role=ep.AFDRole.ATTENTION if source else ep.AFDRole.FFN,
            use_fp8_dispatch=fp8,
            num_max_tokens_per_rank=CAPACITY,
            hidden=HIDDEN,
            num_topk=1,
            num_experts_per_rank=1,
            explicitly_destroy=True,
        )
        payload = (
            (
                x.to(torch.float8_e4m3fn),
                torch.ones((count, HIDDEN // 128), dtype=torch.float32),
            )
            if fp8
            else x
        )

        def forward():
            if source:
                handle, _ = buf.dispatch_send(
                    payload, routes, num_max_tokens_per_rank=CAPACITY, **opts
                )
                return buf.combine_recv(handle)[0]
            rows, _, _, handle, _ = buf.dispatch_recv(
                do_cpu_sync=False, num_max_tokens_per_rank=2, **opts
            )
            assert handle.num_recv_tokens == 4
            assert handle.recv_src_metadata.shape == (4, 3)
            if fp8:
                rows, scales = rows
                assert scales.shape == (4, HIDDEN // 128)
                rows = rows.float() * scales.repeat_interleave(128, dim=1)
            assert rows.shape == (4, HIDDEN)
            buf.combine_send(rows.to(torch.bfloat16), handle)
            return handle.psum_num_recv_tokens_per_scaleup_rank[:3]

        def check(result):
            if source:
                expected = torch.where(routes >= 0, x, 0)
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
            else:
                assert result.tolist() == [1, 1, 3]

        # The declared bucket is four, and rank 2 has three input rows, of which only two are routed.
        check(forward())
        torch.cuda.synchronize()
        dist.barrier(group=group)
        if finished is not None:
            if source:
                routes.zero_()
                buf.dispatch_send(
                    payload, routes, num_max_tokens_per_rank=CAPACITY, **opts
                )
                torch.cuda.synchronize()
            else:
                # Counts 1 + 3 fill the four-row allocation exactly, but sender 2 exceeds its limit.
                check_bucket_rejected(buf, 2, opts)
            finished.wait()
            os._exit(0)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = forward()
        if rank == 2:
            routes[-1] = 0
            routes[0] = -1
        dist.barrier(group=group)
        graph.replay()
        check(result)
        dist.barrier(group=group)
        # Reset before destroying the buffer whose allocations the graph references.
        graph.reset()
        buf.destroy()
        if rank == 0:
            print(
                f"AFD sender bucket with masked routes passed eager and graph: {fp8=}",
                flush=True,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-overflow", action="store_true")
    args = parser.parse_args()
    if args.check_overflow:
        finished = torch.multiprocessing.get_context("spawn").Barrier(2, timeout=120)
        torch.multiprocessing.spawn(run_over_bucket, args=(finished,), nprocs=2)
        finished = torch.multiprocessing.get_context("spawn").Barrier(3, timeout=120)
        torch.multiprocessing.spawn(run_sender_bucket, args=(finished,), nprocs=3)
    else:
        torch.multiprocessing.spawn(run, nprocs=3)
        torch.multiprocessing.spawn(run_sender_bucket, args=(None,), nprocs=3)
