# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure synthetic GEMM overlap or two-batch overlap on real NIXL AFD domains.

A process runs one arm. From runtime/ep, pair fresh processes with
benchmarks.afd.screen --module benchmarks.afd.overlap. See --help for workloads
and arm options.
"""

import argparse
import hashlib
import json
import os
import statistics
import time
from collections import deque
from pathlib import Path

import torch
import torch.distributed as dist

from .comm import locality_pools, logical_work, routes

ROLES = ("attention", "ffn")
DBO_LAYERS = 2
DBO_MICROBATCHES = 2
SCOPE = (
    "Synthetic overlap. Setup, checks, capture and stage diagnostics are outside "
    "block timing. Graph mode replays exchanges. The synthetic GEMM batch "
    "always replays as one launch. Serial compute timing excludes the "
    "inter-phase cohort barrier. Compact ordinary-copy receive. "
    "DBO defers replies until the next use of the slot and drains at step end. "
    "Registered NIXL bytes and PyTorch allocator peaks are reported separately."
)


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--suite", choices=["compute", "dbo"], required=True)
    cli.add_argument("--payload", choices=["bf16", "fp8"], default="bf16")
    cli.add_argument("--ffn-ranks", type=int, default=4)
    cli.add_argument("--attention-ranks", type=int, default=4)
    placement = cli.add_mutually_exclusive_group()
    placement.add_argument(
        "--role-layout", help="Domains in cohort order, e.g. AAFF,AAFF"
    )
    placement.add_argument("--ffn-ranks-per-domain", type=int, default=0)
    cli.add_argument("--hidden", type=int, default=7168)
    cli.add_argument("--experts", type=int, default=128)
    cli.add_argument("--top-k", type=int, default=8)
    cli.add_argument("--capacity", type=int, default=8192)
    cli.add_argument("--tokens", type=int, nargs="+", default=[1, 32, 128, 1024, 8192])
    cli.add_argument(
        "--routing", choices=["random", "strided", "skew"], default="random"
    )
    cli.add_argument(
        "--route-locality", choices=["any", "local", "mixed", "remote"], default="any"
    )
    cli.add_argument("--routing-seed", type=int, default=49001)
    cli.add_argument("--execution", choices=["eager", "graph"], default="graph")
    cli.add_argument(
        "--gemm-size",
        type=int,
        default=2048,
        help="GEMM output width and reduction dimension",
    )
    cli.add_argument(
        "--gemms",
        type=int,
        default=100,
        help="Compute suite only: GEMMs per block per rank",
    )
    cli.add_argument("--warmup", type=int, default=20)
    cli.add_argument("--iterations", type=int, default=40)
    cli.add_argument("--blocks", type=int, default=6)
    cli.add_argument(
        "--arms",
        type=json.loads,
        default={"serial": {"schedule": "serial"}},
        help='One NIXL arm, e.g. {"overlap":{"schedule":"overlap"}}',
    )
    cli.add_argument(
        "--trace-dir",
        type=Path,
        help="Export one separately profiled CUDA timeline per token extent and rank",
    )
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if (
        min(args.tokens) < 1
        or max(args.tokens) > args.capacity
        or len(set(args.tokens)) != len(args.tokens)
    ):
        cli.error("token extents must be unique and within [1, capacity]")
    if (
        min(
            args.ffn_ranks,
            args.attention_ranks,
            args.experts,
            args.top_k,
            args.hidden,
            args.gemm_size,
            args.gemms,
            args.iterations,
            args.blocks,
        )
        < 1
        or args.warmup < 0
    ):
        cli.error(
            "dimensions, GEMM count, iterations and blocks must be positive and warmup nonnegative"
        )
    if (
        args.experts % args.ffn_ranks
        or args.top_k > min(32, args.experts)
        or args.hidden % 256
    ):
        cli.error(
            "experts must split evenly, top-k must fit the experts and be at most 32, and hidden must be a multiple of 256"
        )
    if (
        args.routing == "skew"
        and args.route_locality != "mixed"
        and args.top_k > args.experts // args.ffn_ranks
    ):
        cli.error("top-k exceeds the experts on a hotspot FFN rank")
    if args.suite == "dbo" and args.gemm_size > args.hidden:
        cli.error("the DBO GEMM operates on a prefix of the hidden dimension")
    if args.route_locality == "mixed" and args.top_k < 2:
        cli.error("mixed routing needs top-k of at least two")
    if args.ffn_ranks_per_domain < 0:
        cli.error("FFN ranks per domain must be nonnegative")
    if not isinstance(args.arms, dict) or len(args.arms) != 1:
        cli.error("select one NIXL arm per process")
    ((name, options),) = args.arms.items()
    if not isinstance(options, dict) or set(options) - {"schedule", "_baseline"}:
        cli.error("an arm takes only schedule and optional _baseline")
    schedule = options.get("schedule", "serial")
    if options.get("_baseline", "nixlep") != "nixlep" or schedule not in (
        "serial",
        "overlap",
    ):
        cli.error("the backend must be nixlep and schedule must be serial or overlap")
    plans = None
    if args.role_layout is not None:
        layout = args.role_layout.split(",")
        roles = "".join(layout)
        if (
            not all(layout)
            or len(set(map(len, layout))) != 1
            or set(roles) != {"A", "F"}
            or roles.count("A") != args.attention_ranks
            or roles.count("F") != args.ffn_ranks
        ):
            cli.error(
                "explicit layout must have equal-width A/F domains and match the configured role counts"
            )
        if len(layout) < 2:
            cli.error(
                "overlap qualification requires at least two physical NVLink domains"
            )
        if args.route_locality != "any":
            try:
                plans = locality_pools(args, layout)
            except ValueError as error:
                cli.error(str(error))
    return args, name, schedule, plans


def collective(value):
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, value)
    return gathered


def compact_counts(args, ids, attention):
    """Exact FFN compute row counts known from the matched inputs before capture."""
    counts = torch.zeros(args.ffn_ranks, dtype=torch.long)
    if attention:
        owners = (
            (ids.cpu().long() // (args.experts // args.ffn_ranks)).sort(dim=1).values
        )
        distinct = torch.ones_like(owners, dtype=torch.bool)
        distinct[:, 1:] = owners[:, 1:] != owners[:, :-1]
        counts = owners[distinct].bincount(minlength=args.ffn_ranks)
    dist.all_reduce(counts)
    return counts.tolist()


def exchange(
    buffers,
    batches,
    attention,
    expert_stream,
    projection,
    timestamps=None,
    received_counts=None,
):
    """Finish each microbatch's reply before its next layer uses that slot."""
    pending, outputs = deque(), []
    scheduler = torch.cuda.current_stream()

    def mark(batch, stage):
        if timestamps is not None:
            timestamps[batch][stage].record()

    def finish(batch, item):
        buf = buffers[batch % len(buffers)]
        if attention:
            output, _, event = buf.combine_recv(item)
            if event.event is not None:
                event.current_stream_wait()
            outputs.append(output)
        else:
            reply, handle, ready = item
            if ready is not None:
                scheduler.wait_event(ready)
            mark(batch, "combine_begin")
            buf.combine_send(reply, handle)
            reply.record_stream(scheduler)
        mark(batch, "complete")

    for batch, (payload, ids, weights, n, count) in enumerate(batches):
        if len(pending) == len(buffers):
            finish(batch - len(buffers), pending.popleft())
        buf = buffers[batch % len(buffers)]
        mark(batch, "begin")
        if attention:
            item, _ = buf.dispatch_send(
                payload, ids, weights, num_max_tokens_per_rank=n
            )
            mark(batch, "dispatched")
        else:
            recv, local_ids, _, handle, _ = buf.dispatch_recv(
                num_max_tokens_per_rank=n, do_cpu_sync=False
            )
            if received_counts is not None:
                received_counts.append(handle.num_recv_tokens_device)
            mark(batch, "dispatched")
            rows = recv[0] if isinstance(recv, tuple) else recv
            if expert_stream is None:
                reply = (local_ids >= 0).sum(1, keepdim=True).to(torch.bfloat16)
                item = reply.expand_as(rows).contiguous(), handle, None
            else:
                expert_stream.wait_stream(scheduler)
                with torch.cuda.stream(expert_stream):
                    edge = projection.shape[0]
                    reply = torch.empty_like(rows, dtype=torch.bfloat16)
                    if count:
                        x = rows[:count, :edge].to(torch.bfloat16)
                        mark(batch, "gemm_begin")
                        projected = x @ projection
                        mark(batch, "gemm_end")
                        selected = (local_ids[:count] >= 0).sum(1, keepdim=True)
                        # All channels have the same value. The identity GEMM
                        # preserves it and the selection count preweights the reply.
                        reply[:count] = projected[:, :1] * selected
                    rows.record_stream(expert_stream)
                    local_ids.record_stream(expert_stream)
                    item = reply, handle, expert_stream.record_event()
        pending.append(item)
    for batch, item in enumerate(pending, start=len(batches) - len(pending)):
        finish(batch, item)
    return outputs


def prepare(step, graph_mode):
    if not graph_mode:
        return step
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = step()

    def replay():
        graph.replay()
        return output

    return replay


def event_time(begin, end):
    return begin.elapsed_time(end) * 1000


def timed_block(step, args, schedule, gemm_batch, side):
    main = torch.cuda.current_stream()
    begin, comm_end, gemm_begin, gemm_end, done = (
        torch.cuda.Event(enable_timing=True) for _ in range(5)
    )

    def run_gemms(after):
        side.wait_event(after)
        with torch.cuda.stream(side):
            gemm_begin.record()
            gemm_batch()
            gemm_end.record()

    begin.record()
    if gemm_batch is not None and schedule == "overlap":
        run_gemms(begin)
    for _ in range(args.iterations):
        step()
    comm_end.record()
    if gemm_batch is not None:
        if schedule == "serial":
            # Finish communication on every rank before any rank submits compute.
            comm_end.synchronize()
            dist.barrier()
            run_gemms(comm_end)
        main.wait_event(gemm_end)
    done.record()
    done.synchronize()
    metrics = {"makespan_us": event_time(begin, done)}
    if gemm_batch is not None:
        comm = event_time(begin, comm_end)
        gemm = event_time(gemm_begin, gemm_end)
        metrics.update(
            exchange_us_per_batch=comm / args.iterations,
            gemm_us_per_gemm=gemm / args.gemms,
            comm_elapsed_us=comm,
            gemm_elapsed_us=gemm,
        )
        if schedule == "serial":
            metrics["makespan_us"] = comm + gemm
    else:
        metrics["makespan_us_per_pair"] = metrics["makespan_us"] / (
            args.iterations * DBO_LAYERS
        )
    return metrics


def dbo_diagnostics(step, batches, attention, graph_mode, expected):
    # External timing events survive replay. Use a separate, untimed graph.
    timestamps = []
    for _, _, _, _, count in batches:
        stages = ["begin", "dispatched", "complete"]
        if not attention:
            stages.append("combine_begin")
            if count:
                stages.extend(("gemm_begin", "gemm_end"))
        timestamps.append(
            {
                stage: torch.cuda.Event(enable_timing=True, external=True)
                for stage in stages
            }
        )
    timed_step = prepare(lambda: step(timestamps), graph_mode)
    actual = timed_step()
    torch.cuda.synchronize()
    verify(actual, expected)
    diagnostics = []
    for times in timestamps:
        row = {"dispatch_elapsed_us": event_time(times["begin"], times["dispatched"])}
        if attention:
            row["scheduled_round_trip_us"] = event_time(
                times["begin"], times["complete"]
            )
        else:
            row["combine_send_elapsed_us"] = event_time(
                times["combine_begin"], times["complete"]
            )
            row["gemm_us"] = (
                event_time(times["gemm_begin"], times["gemm_end"])
                if "gemm_begin" in times
                else 0.0
            )
        diagnostics.append(row)
    return diagnostics


def verify(outputs, expected):
    for actual, desired in zip(outputs, expected, strict=True):
        torch.testing.assert_close(actual, desired, rtol=0, atol=0)


def summarize(blocks, diagnostics, work, iterations, schedule):
    fields = blocks[0][0]["timing"]
    role_worst = {
        role: {
            key: statistics.median(
                max(row["timing"][key] for row in block if row["role"] == role)
                for block in blocks
            )
            for key in fields
        }
        for role in ROLES
    }
    span = statistics.median(
        (
            sum(
                max(row["timing"][stage] for row in block)
                for stage in ("comm_elapsed_us", "gemm_elapsed_us")
            )
            if schedule == "serial" and "gemm_elapsed_us" in fields
            else max(row["timing"]["makespan_us"] for row in block)
        )
        for block in blocks
    )
    memory = {
        role: {
            key: max(row[key] for row in diagnostics if row["role"] == role)
            for key in (
                "registered_bytes",
                "torch_peak_allocated_bytes",
                "torch_peak_reserved_bytes",
            )
        }
        for role in ROLES
    }
    stage_rows = {
        role: [
            lane
            for rank in diagnostics
            if rank["role"] == role
            for lane in rank["batches"]
        ]
        for role in ROLES
    }
    throughput = {
        "tokens_per_second": work["source_tokens_per_iteration"]
        * iterations
        * 1e6
        / span
    }
    if "layers_per_step" in work:
        throughput["layer_tokens_per_second"] = (
            throughput["tokens_per_second"] * work["layers_per_step"]
        )
    return role_worst | {
        "median_us": span,
        **throughput,
        "peak_hbm_by_role": memory,
        "stage_diagnostic_max_us_by_role": {
            role: {stage: max(row[stage] for row in rows) for stage in rows[0]}
            for role, rows in stage_rows.items()
            if rows
        },
    }


def native_metadata(ep):
    native = Path(ep._C.__file__)
    include = Path(ep.__file__).parent / "include"
    sources = sorted(include.rglob("*.cuh"))
    if not sources:
        raise RuntimeError(f"No installed nixlEP JIT headers under {include}")
    sha = hashlib.sha256()
    for path in sources:
        sha.update(path.relative_to(include).as_posix().encode() + b"\0")
        sha.update(path.read_bytes())
    return {
        "native_source_sha256": sha.hexdigest(),
        "backend_binary": str(native),
        "backend_binary_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
    }


@torch.inference_mode()
def main():
    args, name, schedule, plans = arguments()
    from nixl.runtime import ep

    from .nixlep import discover_role_layout, make_buffer

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    if dist.get_world_size() != args.ffn_ranks + args.attention_ranks:
        raise ValueError("torchrun world size must equal FFN plus Attention ranks")
    role_layout = discover_role_layout(vars(args), args, dist.group.WORLD)
    if len(role_layout) < 2:
        raise ValueError(
            "overlap qualification requires at least two physical NVLink domains"
        )
    width = len(role_layout[0])
    domain, position = divmod(rank, width)
    if args.route_locality != "any" and plans is None:
        plans = locality_pools(args, role_layout)
    roles = "".join(role_layout)
    attention = roles[rank] == "A"
    role = "attention" if attention else "ffn"
    role_rank = roles.count(roles[rank], 0, rank)
    pools = plans[domain] if attention and plans is not None else None
    is_dbo = args.suite == "dbo"
    slots = DBO_MICROBATCHES if is_dbo and schedule == "overlap" else 1
    graph_mode = args.execution == "graph"
    expert_stream = torch.cuda.Stream()
    edge = args.gemm_size
    projection = (
        None
        if is_dbo and attention
        else torch.eye(edge, dtype=torch.bfloat16, device="cuda")
    )
    gemm_batch = None
    if not is_dbo:
        a = torch.ones_like(projection)
        out = torch.empty_like(projection)

        expert_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(expert_stream):
            torch.mm(a, projection, out=out)
        torch.cuda.current_stream().wait_stream(expert_stream)
        gemm_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gemm_graph, stream=expert_stream):
            for _ in range(args.gemms):
                torch.mm(a, projection, out=out)
        gemm_batch = gemm_graph.replay
    dtype = torch.bfloat16 if args.payload == "bf16" else torch.float8_e4m3fn
    buffers = [
        make_buffer(
            dist.group.WORLD,
            len(role_layout),
            width,
            role=ep.AFDRole.ATTENTION if attention else ep.AFDRole.FFN,
            num_max_tokens_per_rank=args.capacity,
            hidden=args.hidden,
            num_topk=args.top_k,
            num_experts_per_rank=args.experts // args.ffn_ranks,
            use_fp8_dispatch=args.payload == "fp8",
            explicitly_destroy=True,
        )
        for _ in range(slots)
    ]
    if buffers[0]._get_mode() != "hybrid":
        raise RuntimeError(
            "runtime selected a non-hybrid transport for multi-domain overlap"
        )
    registered = sum(buf.runtime.get_local_peer_info()[3] for buf in buffers)
    cells = []
    for n in args.tokens:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        batches, expected, batch_work, relay_models = [], [], [], []
        for batch in range(DBO_LAYERS * DBO_MICROBATCHES if is_dbo else 1):
            value = batch + 1
            ids = (
                routes(args, role_rank + batch * args.attention_ranks, n, pools)
                if attention
                else None
            )
            weights = (
                torch.full((n, args.top_k), 1 / args.top_k, device="cuda")
                if attention
                else None
            )
            work, relay = logical_work(
                args, n, ids, weights, role, role_rank, role_layout
            )
            counts = compact_counts(args, ids, attention)
            assert sum(counts) == work["compact_rows"]
            payload = None
            if attention:
                payload = torch.full(
                    (n, args.hidden), value, dtype=torch.bfloat16, device="cuda"
                ).to(dtype)
                if args.payload == "fp8":
                    payload = payload, torch.ones(
                        (n, args.hidden // 128), device="cuda"
                    )
                expected.append(
                    torch.full(
                        (n, args.hidden),
                        value * args.top_k,
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                )
                ids = ids.to(ep.topk_idx_t)
            batches.append(
                (payload, ids, weights, n, 0 if attention else counts[role_rank])
            )
            relay_models.append(relay)
            batch_work.append(
                work | {"compact_rows_per_ffn": counts, "activation_value": value}
            )
        work = {
            "batches": batch_work,
            "source_tokens_per_iteration": sum(
                w["source_tokens"] for w in batch_work[:DBO_MICROBATCHES]
            ),
            "iterations_per_block": args.iterations,
            "gemm_size": edge,
            "gemm_work": (
                "one GEMM per nonempty compact FFN receive, at its actual row count"
                if is_dbo
                else {"square_gemms_per_rank_per_block": args.gemms}
            ),
        }
        if is_dbo:
            work.update(layers_per_step=DBO_LAYERS, microbatches=DBO_MICROBATCHES)

        def step(timestamps=None, received_counts=None):
            return exchange(
                buffers,
                batches,
                attention,
                expert_stream if is_dbo else None,
                projection,
                timestamps,
                received_counts,
            )

        received_counts = []
        outputs = step(received_counts=received_counts)
        torch.cuda.synchronize()
        verify(outputs, expected)
        if not attention:
            for actual, batch in zip(received_counts, batches, strict=True):
                assert actual.item() == batch[-1], (rank, actual.item(), batch[-1])
        del outputs, received_counts
        dist.barrier()
        run = prepare(step, graph_mode)
        for _ in range(max(1, args.warmup)):
            outputs = run()
        torch.cuda.synchronize()
        verify(outputs, expected)
        del outputs
        blocks = []
        for _ in range(args.blocks):
            dist.barrier()
            metrics = timed_block(run, args, schedule, gemm_batch, expert_stream)
            blocks.append(collective({"rank": rank, "role": role, "timing": metrics}))
        # Snapshot allocations from warmup and measurement before diagnostic graphs or the profiler.
        hbm = {
            "registered_bytes": registered,
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        dist.barrier()
        if args.trace_dir is not None:
            args.trace_dir.mkdir(parents=True, exist_ok=True)
            dist.barrier()
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                timed_block(run, args, schedule, gemm_batch, expert_stream)
            prof.export_chrome_trace(
                str(args.trace_dir / f"{args.output.stem}-n{n}-rank{rank}.json")
            )
        del run
        diagnostics = collective(
            {
                "rank": rank,
                "role": role,
                **hbm,
                "batches": (
                    dbo_diagnostics(step, batches, attention, graph_mode, expected)
                    if is_dbo
                    else []
                ),
            }
        )
        summary = summarize(blocks, diagnostics, work, args.iterations, schedule)
        cells.append(
            {
                "tokens": n,
                "work": work,
                "logical_cross_domain_payload_by_batch": relay_models,
                "blocks": blocks,
                "diagnostics": diagnostics,
                "summary": {name: summary},
            }
        )
        if rank == 0:
            print(json.dumps({"tokens": n, "arm": name} | summary), flush=True)
        del step, expected
        batches.clear()
    metadata = collective(
        native_metadata(ep)
        | {
            "rank": rank,
            "role": role,
            "role_rank": role_rank,
            "device": torch.cuda.get_device_name(),
            "device_uuid": str(
                torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
            ),
            "torch": torch.__version__,
            "receive_layout": "compact",
            "transport_sms": buffers[0].num_launch_sms,
            "transport_mode": "hybrid",
            "nvlink_domain": domain,
            "nvlink_position": position,
            "role_layout": role_layout,
            "slots": slots,
            "schedule": schedule,
            "jit_extra_flags": os.getenv("NIXL_EP_JIT_EXTRA_FLAGS", ""),
        }
    )
    dist.barrier()
    for buf in buffers:
        buf.destroy()
    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        metric = "median across blocks of slowest-rank makespan per block"
        if not is_dbo and schedule == "serial":
            metric = "median across blocks of the sum of the slowest communication and GEMM phases"
        args.output.write_text(
            json.dumps(
                {
                    "args": vars(args),
                    "metadata": metadata,
                    "cells": cells,
                    "scope": SCOPE,
                    "metric": metric,
                    "time": time.time(),
                },
                default=str,
                indent=1,
            )
            + "\n"
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
