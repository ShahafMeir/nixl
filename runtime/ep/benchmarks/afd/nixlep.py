# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ordinary-copy benchmark adapter for nixlEP."""

import hashlib
from collections import namedtuple
from pathlib import Path

import torch

from nixl.runtime import ep  # type: ignore[attr-defined]

WorkerReceive = namedtuple(
    "WorkerReceive",
    "recv_x recv_sf recv_topk_weights expert_ends expert_counts host_counts receipt",
)


def source_dispatch(buffer, x, ids, weights, scale, bucket, alignment):
    payload = x if scale is None else (x, scale)
    handle, _ = buffer.dispatch_send(
        payload,
        ids,
        weights,
        num_max_tokens_per_rank=bucket,
        do_expand=True,
        expert_alignment=alignment,
    )
    return handle


def worker_receive(buffer, bucket, alignment, do_cpu_sync=False):
    payload, _, weights, handle, _ = buffer.dispatch_recv(
        with_weights=True,
        num_max_tokens_per_rank=bucket,
        do_expand=True,
        expert_alignment=alignment,
        do_cpu_sync=do_cpu_sync,
    )
    x, sf = payload if isinstance(payload, tuple) else (payload, None)
    return WorkerReceive(
        x,
        sf,
        weights,
        handle.psum_num_recv_tokens_per_expert,
        handle.num_unaligned_recv_tokens_per_expert,
        handle.num_recv_tokens_per_expert_list,
        handle,
    )


def worker_reply(buffer, output, receipt):
    buffer.combine_send(output, receipt)


def source_collect(buffer, handle):
    return buffer.combine_recv(handle)[0]


def decode_relay_profile(slots):
    """Read the one-slot hybrid workspace layout documented in layout.cuh."""
    if len(slots) != 64 or min(slots[0], slots[14]) <= 0:
        raise RuntimeError(
            "Missing hybrid profile stamps. Set NIXL_EP_ADAPTIVE_PROFILE=1."
        )

    def elapsed(begin, end):
        return (
            max(0, slots[end] - slots[begin]) if slots[begin] and slots[end] else None
        )

    return {
        "dispatch_entry_to_last_forward_ns": elapsed(0, 11),
        "dispatch_forward_tail_after_scaleout_ns": elapsed(10, 11),
        "combine_entry_to_last_forward_ns": elapsed(14, 31),
        "combine_forward_tail_after_scaleup_ns": elapsed(27, 31),
        "sampled_combine_scaleup_tail_wait_ns": slots[44],
        "sampled_combine_own_domain_forward_rows": slots[48],
        "sampled_combine_remote_forward_rows": slots[50],
    }


def discover_role_layout(config, args, group):
    domains, width = ep.get_physical_domain_size(group)
    if args.role_layout is not None:
        layout = args.role_layout.split(",")
        if len(layout) != domains or any(len(roles) != width for roles in layout):
            raise ValueError(
                f"--role-layout must match the discovered {domains} x {width} NVLink topology"
            )
        return layout

    ffn = config["ffn_ranks"]
    per_domain = config["ffn_ranks_per_domain"]
    if per_domain:
        if not 0 < per_domain <= width or per_domain * domains != ffn:
            raise ValueError(
                f"--ffn-ranks-per-domain must assign {ffn} FFN ranks across {domains} NVLink domains of width {width}"
            )
        return ["F" * per_domain + "A" * (width - per_domain)] * domains

    roles = "F" * ffn + "A" * config["attention_ranks"]
    return [roles[start : start + width] for start in range(0, len(roles), width)]


class Arm:
    def __init__(self, name, config, overrides, args, group, *, role_layout=None):
        self.layout = overrides.pop("receive_layout", "expert-major")
        if self.layout not in ("compact", "expert-major"):
            raise ValueError(f"unsupported receive layout: {self.layout}")
        self.alignment = overrides.pop(
            "expert_alignment", 128 if self.layout == "expert-major" else 1
        )
        if self.layout == "compact" and self.alignment != 1:
            raise ValueError("compact receive requires expert_alignment=1")
        if overrides:
            raise ValueError(f"unsupported nixlEP options: {sorted(overrides)}")
        if config["num_sms"]:
            raise ValueError(
                "nixlEP directional operations choose their SM count automatically"
            )
        self.expanded_output_bytes: dict[int, int] = {}
        self.name = name
        self.config = config
        ffn = config["ffn_ranks"]
        if role_layout is None and (
            args.role_layout is not None or config["ffn_ranks_per_domain"]
        ):
            role_layout = discover_role_layout(config, args, group)
        roles = (
            "".join(role_layout)
            if role_layout
            else "F" * ffn + "A" * config["attention_ranks"]
        )
        rank = group.rank()
        self.role = "ffn" if roles[rank] == "F" else "attention"
        self.role_rank = roles.count(roles[rank], 0, rank)
        self.buffer = ep.ElasticBuffer(
            group=group,
            role=ep.AFDRole.FFN if self.role == "ffn" else ep.AFDRole.ATTENTION,
            num_max_tokens_per_rank=config["capacity_tokens_per_rank"],
            hidden=config["hidden_size"],
            num_topk=config["top_k"],
            num_experts_per_rank=config["num_experts"] // ffn,
            use_fp8_dispatch=config["payload"] == "fp8",
            explicitly_destroy=True,
        )
        _, self.domain_width = self.buffer.get_physical_domain_size()
        self.role_layout = [
            roles[start : start + self.domain_width]
            for start in range(0, len(roles), self.domain_width)
        ]

    def prepare(self, n, x, ids, weights, scale, graph, counts):
        ids = ids.to(ep.topk_idx_t)
        payload = x if scale is None else (x, scale)
        self.result = None

        def compact(verify=False):
            if self.role == "attention":
                source_handle, _ = self.buffer.dispatch_send(
                    payload, ids, weights, num_max_tokens_per_rank=n
                )
                self.result, _, _ = self.buffer.combine_recv(source_handle)
            else:
                rows, local_ids, local_weights, worker_handle, _ = (
                    self.buffer.dispatch_recv(
                        with_weights=True, num_max_tokens_per_rank=n, do_cpu_sync=False
                    )
                )
                # IBM supplies a preweighted one per selected expert. Compact rows
                # coalesce selections; their order can change on every exchange.
                reply = (local_ids >= 0).sum(1, keepdim=True).to(torch.bfloat16)
                self.buffer.combine_send(
                    reply.expand(-1, self.config["hidden_size"]).contiguous(),
                    worker_handle,
                )
                if verify:
                    count = int(worker_handle.num_recv_tokens_device.item())
                    local_ids, local_weights = local_ids[:count], local_weights[:count]
                    valid = local_ids >= 0
                    actual = local_ids[valid].long().bincount(minlength=len(counts))
                    assert actual.tolist() == counts, (actual.tolist(), counts)
                    assert torch.all(
                        local_weights[valid] == 1 / self.config["top_k"]
                    ).item()

        expert = None

        def expanded(verify=False):
            nonlocal expert
            if self.role == "attention":
                handle = source_dispatch(
                    self.buffer, x, ids, weights, scale, n, self.alignment
                )
                self.result = source_collect(self.buffer, handle)
            else:
                received = worker_receive(self.buffer, n, self.alignment)
                if expert is None:
                    expert = torch.ones_like(received.recv_x, dtype=torch.bfloat16)
                worker_reply(self.buffer, expert, received.receipt)
                if verify:
                    self.expanded_output_bytes[n] = sum(
                        t.nbytes
                        for t in (
                            received.recv_x,
                            received.recv_sf,
                            received.recv_topk_weights,
                        )
                        if t is not None
                    )
                    assert received.expert_counts.tolist() == counts
                    for count, end in zip(
                        counts, received.expert_ends.tolist(), strict=True
                    ):
                        valid = received.recv_topk_weights[end - count : end]
                        assert torch.all(valid == 1 / self.config["top_k"]).item()

        exchange = expanded if self.layout == "expert-major" else compact
        exchange(verify=True)
        exchange()
        torch.cuda.synchronize()
        torch.distributed.barrier()
        # Keep converted route IDs and the prefilled reply alive at their captured addresses.
        self.eager_exchange = exchange
        self.graph = None
        if graph:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                exchange()
        self.exchange = self.graph.replay if graph else exchange

    def check(self, top_k):
        if self.role == "attention":
            torch.testing.assert_close(
                self.result, torch.full_like(self.result, top_k), rtol=0, atol=0
            )

    def metadata(self):
        native = Path(ep._C.__file__)
        include = Path(ep.__file__).parent / "include"
        sources = sorted(include.rglob("*.cuh"))
        if not sources:
            raise RuntimeError(f"No installed nixlEP JIT headers under {include}")
        sha = hashlib.sha256()
        for path in sources:
            sha.update(path.relative_to(include).as_posix().encode() + b"\0")
            sha.update(path.read_bytes())
        metadata = {
            "backend": "nixlep",
            "config": self.config,
            "native_source_sha256": sha.hexdigest(),
            "backend_binary": str(native),
            "receive_layout": self.layout,
            "reply_preparation": (
                "preweighted BF16 ones prepared outside timing"
                if self.layout == "expert-major"
                else "per-exchange count of local selections and BF16 row materialization inside timing"
            ),
            "registered_bytes": self.buffer.get_local_peer_info()[3],
            "registered_token_bytes": self.buffer.num_bytes,
            "control_workspace_bytes": self.buffer.get_local_peer_info()[3]
            - self.buffer.num_bytes,
            "expanded_ffn_output_bytes_by_bucket": self.expanded_output_bytes,
            "transport_sms": self.buffer.get_topology()[1],
            "transport_mode": self.buffer.get_topology()[0],
            "expert_alignment": self.alignment,
            "host_receive_counts": False,
        }
        if len(self.role_layout) > 1:
            rank = self.buffer.rank_idx
            domain, position = divmod(rank, self.domain_width)
            metadata.update(
                {
                    "nvlink_domain": domain,
                    "nvlink_position": position,
                    "role_layout": self.role_layout,
                    "remote_forwarders_by_domain": {
                        target: target * self.domain_width + position
                        for target, roles in enumerate(self.role_layout)
                        if self.role == "attention"
                        and target != domain
                        and "F" in roles
                    },
                }
            )
        return metadata

    def release(self):
        self.exchange = self.graph = self.eager_exchange = self.result = None

    def close(self):
        self.buffer.destroy()
