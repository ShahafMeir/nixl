# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Time one AFD backend per torchrun process group; screen.py pairs fresh runs.

Adapted from IBM afdEP-comm benchmarks/comm.py at 575d2f9.
"""
import argparse
import hashlib
import json
import math
import os
import statistics
import time
from importlib import import_module
from pathlib import Path

import torch
import torch.distributed as dist

METRIC = "per block: max Attention-rank CUDA-event us per exchange"
SCOPE = "role round trip; initialization, correctness checks and capture excluded; graph replay included"
RELAY_PROFILE_SCOPE = (
    "One eager one-slot exchange per sample, with the workspace cleared between samples. "
    "Completion stamps are rank-local deltas across all forwarding warps. Combine tail "
    "wait includes readiness scans, and wait and row counts sample the first forwarding warp of block 0."
)


BACKENDS = ("nixlep", "afdep", "fastafd")


def locality_pools(args, role_layout):
    """Plan distinct expert selections for each NVLink domain with attention."""
    experts_per_ffn = args.experts // args.ffn_ranks
    ffn_domains = [
        domain
        for domain, roles in enumerate(role_layout)
        for role in roles
        if role == "F"
    ]
    plans = {}
    for domain, roles in enumerate(role_layout):
        if "A" not in roles:
            continue
        local, remote = [], []
        for owner, ffn_domain in enumerate(ffn_domains):
            pool = local if domain == ffn_domain else remote
            if not pool or args.routing != "skew":
                pool.extend(
                    range(owner * experts_per_ffn, (owner + 1) * experts_per_ffn)
                )
        top_k = args.top_k
        local_k = top_k if args.route_locality == "local" else 0
        if args.route_locality == "mixed":
            local_k = min(max(top_k // 2, top_k - len(remote)), len(local), top_k - 1)
        remote_k = top_k - local_k
        if (
            local_k > len(local)
            or remote_k > len(remote)
            or (args.route_locality == "mixed" and min(local_k, remote_k) < 1)
        ):
            raise ValueError(
                f"route locality {args.route_locality!r} cannot supply top-k={top_k} "
                f"for Attention in NVLink domain {domain} "
                f"({len(local)} local and {len(remote)} remote experts in the routing pools)"
            )
        plans[domain] = [
            (pool, k) for pool, k in ((local, local_k), (remote, remote_k)) if k
        ]
    return plans


def routes(args, source, n, pools=None, *, device="cuda"):
    """Deterministic strided/skew patterns or seeded random top-k routes."""
    local_experts = args.experts // args.ffn_ranks
    route_experts = local_experts if args.routing == "skew" else args.experts
    generator = None
    if args.routing == "random":
        generator = torch.Generator(device=device).manual_seed(
            args.routing_seed + source
        )

    def select(experts, k):
        if generator is not None:
            return (
                torch.rand((n, experts), generator=generator, device=device)
                .topk(k, dim=1)
                .indices
            )
        stride = 5 if math.gcd(5, experts) == 1 else 1
        return (
            torch.arange(n, device=device)[:, None] * 3
            + torch.arange(k, device=device)[None, :] * stride
            + source
        ) % experts

    if pools is None:
        return select(route_experts, args.top_k)
    return torch.cat(
        [torch.tensor(pool, device=device)[select(len(pool), k)] for pool, k in pools],
        dim=1,
    )


def logical_work(args, n, ids, weights, role, role_rank, role_layout=None):
    """Include every source's ordered routes and weights in the cross-arm comparison."""
    local = None
    if role == "attention":
        cpu_ids = ids.long().cpu()
        owners = (cpu_ids // (args.experts // args.ffn_ranks)).sort(dim=1).values
        distinct_ffn = torch.ones_like(owners, dtype=torch.bool)
        distinct_ffn[:, 1:] = owners[:, 1:] != owners[:, :-1]
        local = {
            "rank": dist.get_rank(),
            "source": role_rank,
            "routes_sha256": hashlib.sha256(cpu_ids.numpy().tobytes()).hexdigest(),
            "weights_sha256": hashlib.sha256(
                weights.cpu().numpy().tobytes()
            ).hexdigest(),
            "per_expert": cpu_ids.flatten().bincount(minlength=args.experts).tolist(),
            "compact_rows": int(distinct_ffn.sum()),
        }
        if role_layout and len(role_layout) > 1:
            ffn_domains = torch.tensor(
                [
                    domain
                    for domain, roles in enumerate(role_layout)
                    for c in roles
                    if c == "F"
                ]
            )
            domains = ffn_domains[owners]
            remote = domains != local["rank"] // len(role_layout[0])
            distinct_domain = torch.ones_like(remote)
            distinct_domain[:, 1:] = domains[:, 1:] != domains[:, :-1]
            local["cross_domain_rows"] = (
                domains[remote & distinct_domain]
                .bincount(minlength=len(role_layout))
                .tolist()
            )
            local["remote_ffn_deliveries"] = (
                domains[remote & distinct_ffn]
                .bincount(minlength=len(role_layout))
                .tolist()
            )
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    sources = sorted((s for s in gathered if s is not None), key=lambda s: s["source"])
    per_expert = list(
        map(sum, zip(*(s.pop("per_expert") for s in sources), strict=True))
    )
    cross_domain = None
    if role_layout and len(role_layout) > 1:
        by_source = {s["rank"]: s.pop("cross_domain_rows") for s in sources}
        by_relay = {}
        width = len(role_layout[0])
        for source in sources:
            rank = source["rank"]
            deliveries = source.pop("remote_ffn_deliveries")
            for domain, count in enumerate(by_source[rank]):
                if count:
                    relay = domain * width + rank % width
                    records = by_relay.setdefault(
                        relay,
                        {
                            "activation_records": 0,
                            "reply_records": 0,
                            "distinct_ffn_deliveries": 0,
                        },
                    )
                    records["activation_records"] += count
                    records["reply_records"] += count
                    records["distinct_ffn_deliveries"] += deliveries[domain]
        rows = sum(map(sum, by_source.values()))
        dispatch_row_bytes = (
            args.hidden * 2
            if args.payload == "bf16"
            else args.hidden + 4 * (args.hidden // 128)
        )
        # Estimate activation traffic from the routes with one row per token/domain.
        cross_domain = {
            "model": "one activation and one reduced reply per token and remote FFN domain, with one delivery per token and destination FFN rank",
            "rows_by_attention_rank_and_destination_domain": by_source,
            "records_by_remote_relay_rank": by_relay,
            "rows": rows,
            "dispatch_payload_bytes": rows * dispatch_row_bytes,
            "combine_payload_bytes": rows * args.hidden * 2,
        }
    work = {
        "attention_sources": sources,
        "source_tokens": n * len(sources),
        "useful_expert_rows": sum(per_expert),
        "compact_rows": sum(s["compact_rows"] for s in sources),
        "per_expert": per_expert,
        "payload": args.payload,
        "hidden": args.hidden,
        "top_k": args.top_k,
        "weight_per_selection": 1 / args.top_k,
        "preweighted_reply_per_selection": 1,
    }
    return work, cross_domain


def timed(exchange, iterations):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        exchange()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iterations


def relay_profile(arm, decode, samples):
    read = arm.buffer.runtime.read_profile
    read()  # Clear stamps and counters from correctness checks and warmup.
    local = []
    for _ in range(samples):
        dist.barrier()
        arm.exchange()
        local.append(read())
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    return {
        "profiling_status": "enabled",
        "scope": RELAY_PROFILE_SCOPE,
        "samples_per_rank": samples,
        "ranks": [
            {"rank": rank, "samples": [decode(slots) for slots in rank_samples]}
            for rank, rank_samples in enumerate(gathered)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", choices=["bf16", "fp8"], default="bf16")
    parser.add_argument("--ffn-ranks", type=int, default=2)
    parser.add_argument("--attention-ranks", type=int, default=2)
    parser.add_argument(
        "--ffn-ranks-per-domain",
        type=int,
        default=0,
        help="FFN ranks are the first N of every NVLink domain (0: ranks [0, F))",
    )
    parser.add_argument(
        "--role-layout",
        help="nixlEP only: comma-separated NVLink domains in cohort rank order, e.g. AFFF,AFFF",
    )
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--capacity", type=int, default=2048)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 32, 128, 2048])
    parser.add_argument("--execution", choices=["eager", "graph"], default="eager")
    parser.add_argument(
        "--hybrid",
        choices=["on", "off"],
        default="on",
        help="reference backends' hybrid switch; nixlEP derives its mode from topology",
    )
    parser.add_argument("--num-sms", type=int, default=0)
    parser.add_argument(
        "--routing", choices=["strided", "random", "skew"], default="random"
    )
    parser.add_argument(
        "--route-locality",
        choices=["any", "local", "mixed", "remote"],
        default="any",
        help="nixlEP only: select experts in local, both local and remote, or remote NVLink domains",
    )
    parser.add_argument("--routing-seed", type=int, default=49001)
    parser.add_argument(
        "--arms",
        type=json.loads,
        default={"nixlep": {}},
        help='JSON {"name": {Config overrides}} for one backend process',
    )
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument(
        "--relay-profile-samples",
        type=int,
        default=0,
        help="one-slot hybrid nixlEP profiling samples per rank and token extent instead of timing",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.tokens) < 1 or max(args.tokens) > args.capacity:
        parser.error("tokens must be in [1,capacity]")
    if min(args.iterations, args.blocks) < 1 or args.warmup < 0:
        parser.error("iterations and blocks must be positive; warmup nonnegative")
    if not isinstance(args.arms, dict) or len(args.arms) != 1:
        parser.error(
            "select one arm per process, or use benchmarks.afd.screen to compare arms"
        )
    if (
        min(args.ffn_ranks, args.attention_ranks, args.experts, args.top_k, args.hidden)
        < 1
        or args.experts % args.ffn_ranks
    ):
        parser.error(
            "positive dimensions and an equal expert count per FFN are required"
        )
    selectable = (
        args.experts // args.ffn_ranks
        if args.routing == "skew" and args.route_locality != "mixed"
        else args.experts
    )
    if args.top_k > selectable:
        parser.error(
            "top-k exceeds the distinct experts available under this routing pattern"
        )
    common = {
        "capacity_tokens_per_rank": args.capacity,
        "hidden_size": args.hidden,
        "num_experts": args.experts,
        "top_k": args.top_k,
        "ffn_ranks": args.ffn_ranks,
        "attention_ranks": args.attention_ranks,
        "ffn_ranks_per_domain": args.ffn_ranks_per_domain,
        "payload": args.payload,
        "allow_hybrid_mode": args.hybrid == "on",
        "num_sms": args.num_sms,
    }
    name, overrides = next(iter(args.arms.items()))
    overrides = dict(overrides)
    backend = overrides.pop("_baseline", name)
    if backend not in BACKENDS:
        raise ValueError(
            f"unknown AFD backend {backend!r}; custom arm names require _baseline"
        )
    if args.relay_profile_samples < 0:
        parser.error("--relay-profile-samples must be nonnegative")
    if args.relay_profile_samples and (
        backend != "nixlep"
        or args.execution != "eager"
        or os.environ.get("NIXL_EP_ADAPTIVE_PROFILE") != "1"
    ):
        parser.error(
            "relay profiling requires nixlEP, eager execution and NIXL_EP_ADAPTIVE_PROFILE=1"
        )
    plans = None
    if args.route_locality != "any":
        if backend != "nixlep":
            parser.error(
                "--route-locality with local, mixed, or remote requires nixlEP"
            )
        if args.route_locality == "mixed" and args.top_k < 2:
            parser.error("--route-locality mixed requires --top-k of at least 2")
    if args.role_layout is not None:
        if backend != "nixlep" or args.ffn_ranks_per_domain:
            parser.error(
                "--role-layout requires nixlEP and cannot be combined with --ffn-ranks-per-domain"
            )
        domains = args.role_layout.split(",")
        roles = "".join(domains)
        if (
            not all(domains)
            or len(set(map(len, domains))) != 1
            or set(roles) != {"A", "F"}
            or roles.count("A") != args.attention_ranks
            or roles.count("F") != args.ffn_ranks
        ):
            parser.error(
                "--role-layout requires equal-width A/F domains and the configured role counts"
            )
        if args.route_locality != "any":
            try:
                plans = locality_pools(args, domains)
            except ValueError as error:
                parser.error(str(error))
    if common.keys() & overrides.keys():
        raise ValueError(
            "workload options must be specified on the common command line"
        )
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    world = dist.get_world_size()
    if world != args.ffn_ranks + args.attention_ranks:
        raise ValueError("torchrun world size must equal FFN plus Attention ranks")
    module = import_module(f".{backend}", package=__package__)
    group = dist.group.WORLD
    pools = None
    if args.route_locality != "any":
        role_layout = module.discover_role_layout(common, args, group)
        if plans is None:
            plans = locality_pools(args, role_layout)
        # Only Attention sends routes. FFN-only domains can reuse any plan for the unused IDs.
        pools = plans.get(rank // len(role_layout[0]), next(iter(plans.values())))
        arm = module.Arm(name, common, overrides, args, group, role_layout=role_layout)
    else:
        arm = module.Arm(name, common, overrides, args, group)
    if args.relay_profile_samples and len(arm.role_layout) < 2:
        raise ValueError("relay profiling requires multiple physical NVLink domains")
    attention = arm.role == "attention"
    source = arm.role_rank if attention else 0
    dtype = torch.bfloat16 if args.payload == "bf16" else torch.float8_e4m3fn
    cells = []
    for n in args.tokens:
        x = torch.ones((n, args.hidden), dtype=dtype, device="cuda")
        ids = routes(args, source, n, pools)
        weights = torch.full((n, args.top_k), 1 / args.top_k, device="cuda")
        scale = (
            torch.ones((n, args.hidden // 128), device="cuda")
            if args.payload == "fp8"
            else None
        )
        work, cross_domain = logical_work(
            args,
            n,
            ids,
            weights,
            arm.role,
            arm.role_rank,
            getattr(arm, "role_layout", None),
        )
        local_experts = args.experts // args.ffn_ranks
        begin = arm.role_rank * local_experts
        counts = (
            work["per_expert"][begin : begin + local_experts] if not attention else []
        )
        arm.prepare(n, x, ids, weights, scale, args.execution == "graph", counts)
        for _ in range(args.warmup):
            arm.exchange()
        torch.cuda.synchronize()
        arm.check(args.top_k)
        dist.barrier()
        cell = {"tokens": n, "work": work}
        if args.relay_profile_samples:
            cell["relay_profile"] = relay_profile(
                arm, module.decode_relay_profile, args.relay_profile_samples
            )
        else:
            blocks = []
            for _ in range(args.blocks):
                dist.barrier()
                us = timed(arm.exchange, args.iterations)
                gathered = [None] * world
                dist.all_gather_object(
                    gathered, {"rank": rank, "attention": attention, "us": {name: us}}
                )
                blocks.append({"order": [name], "ranks": gathered})
            values = [
                max(r["us"][name] for r in b["ranks"] if r["attention"]) for b in blocks
            ]
            summary = {name: {"median_us": statistics.median(values)}}
            cell.update(blocks=blocks, summary=summary)
        arm.check(args.top_k)
        arm.release()
        torch.cuda.synchronize()
        dist.barrier()
        if cross_domain is not None:
            cell["logical_cross_domain_payload"] = cross_domain
        cells.append(cell)
        if rank == 0 and not args.relay_profile_samples:
            print(json.dumps({"tokens": n, "arm": name} | summary[name]), flush=True)
        del x, ids, weights, scale
    metadata = arm.metadata()
    with open(metadata["backend_binary"], "rb") as binary:
        binary_sha = hashlib.sha256(binary.read()).hexdigest()
    metadata.update(
        {
            "rank": rank,
            "role": arm.role,
            "role_rank": arm.role_rank,
            "backend_binary_sha256": binary_sha,
            "device": torch.cuda.get_device_name(),
            "device_uuid": str(
                torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
            ),
            "torch": torch.__version__,
        }
    )
    gathered = [None] * world
    dist.all_gather_object(gathered, metadata)
    arm.close()
    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "args": vars(args) | {"output": str(args.output)},
                    "metadata": gathered,
                    "cells": cells,
                    "metric": (
                        "relay workspace profile"
                        if args.relay_profile_samples
                        else METRIC
                    ),
                    "scope": (
                        RELAY_PROFILE_SCOPE if args.relay_profile_samples else SCOPE
                    ),
                    "time": time.time(),
                },
                indent=1,
            )
            + "\n"
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
