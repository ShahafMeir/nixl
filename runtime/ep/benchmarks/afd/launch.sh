#!/usr/bin/env bash
# Launch one hybrid AFD comparison from runtime/ep on every node.
# The double-batch overlap suite requires a slot-enabled nixlEP build.
# Use one visible four-GPU NVLink clique per node. NVLink discovery verifies the layout.
set -euo pipefail

if [[ $# != 4 ]]; then
    cat <<'USAGE'
Usage: launch.sh <5a3f|6a2f|7a5f|8a4f|dedicated> <comm|compute|dbo> <locality> <routing>

Run each fixture with all three suites. The representative routing cells are:
  5a3f         AAAF,AAFF       local/strided, mixed/strided, remote/strided, any/skew
  6a2f         AAAF,AAAF       local/strided, mixed/strided, remote/strided, any/skew
  7a5f         AAAA,AAAF,FFFF  remote/strided, any/random, any/skew
  8a4f         AAAA,AAAA,FFFF  remote/strided, remote/skew
  dedicated    AAAA,FFFF       remote/strided, remote/skew

An Attention-only domain cannot produce a strict local/mixed cell.
Check 7a5f any/random relay records for the realized routes, especially at decode extents.
The communication default is same-binary A/A. Set COMM_ARMS to explicit NIXL-only
baseline and candidate overrides for the transport choice being measured.
Compute compares serial and co-run GEMMs. DBO compares one-slot serial and two slots.

Set MASTER_ADDR, MASTER_PORT and SHARED_OUT on all launcher nodes with matching
NIXL/UCX settings. Set NODE_RANK or use SLURM_PROCID from one launcher per node.
Allow eight consecutive rendezvous ports for each comparison, or use disjoint ranges
for concurrent comparisons. Set DRY_RUN=1 to print the command, or EXECUTION=eager
to time exchanges without CUDA graph replay.
Set AFD_RELAY_PROFILE_SAMPLES to a positive count for a separate eager nixlEP
communication diagnostic with the same route fixture.
USAGE
    exit 2
fi

fixture=$1
suite=$2
locality=$3
routing=$4
case "$fixture" in
    5a3f) nodes=2; layout=AAAF,AAFF; attention=5; ffn=3 ;;
    6a2f) nodes=2; layout=AAAF,AAAF; attention=6; ffn=2 ;;
    7a5f) nodes=3; layout=AAAA,AAAF,FFFF; attention=7; ffn=5 ;;
    8a4f) nodes=3; layout=AAAA,AAAA,FFFF; attention=8; ffn=4 ;;
    dedicated) nodes=2; layout=AAAA,FFFF; attention=4; ffn=4 ;;
    *) echo "Unknown fixture: $fixture" >&2; exit 2 ;;
esac

case "$suite" in
    comm)
        module='comm'
        arms=${COMM_ARMS:-'{"aa0":{"_baseline":"nixlep","receive_layout":"compact"},"aa1":{"_baseline":"nixlep","receive_layout":"compact"}}'}
        options=()
        ;;
    compute|dbo)
        module='overlap'
        arms='{"serial":{"schedule":"serial"},"overlap":{"schedule":"overlap"}}'
        options=(--suite "$suite")
        ;;
    *) echo "Unknown suite: $suite" >&2; exit 2 ;;
esac

case "$fixture/$locality" in
    7a5f/local|7a5f/mixed|8a4f/local|8a4f/mixed|dedicated/local|dedicated/mixed)
        echo "The $fixture fixture contains an Attention-only domain" >&2
        exit 2
        ;;
esac

node_rank=${NODE_RANK:-${SLURM_PROCID:-}}
: "${node_rank:?Set NODE_RANK or SLURM_PROCID}"
: "${MASTER_ADDR:?Set MASTER_ADDR}" "${MASTER_PORT:?Set MASTER_PORT}" "${SHARED_OUT:?Set SHARED_OUT}"
execution=${EXECUTION:-graph}
workload=(--role-layout "$layout" --attention-ranks "$attention" --ffn-ranks "$ffn"
    --experts 120 --top-k 8 --hidden 7168 --tokens 1 32 128 1024 8192 --capacity 8192
    --route-locality "$locality" --routing "$routing"
)
stem="$SHARED_OUT/$fixture-$suite-$locality-$routing"
profile_samples=${AFD_RELAY_PROFILE_SAMPLES:-0}
if [[ ! $profile_samples =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "AFD_RELAY_PROFILE_SAMPLES must be a nonnegative integer" >&2
    exit 2
fi
if [[ $profile_samples != 0 ]]; then
    if [[ $suite != comm ]]; then
        echo "Relay profiling requires a communication cell" >&2
        exit 2
    fi
    command=(
        env NIXL_EP_ADAPTIVE_PROFILE=1 python -m torch.distributed.run
        --nnodes "$nodes" --nproc-per-node 4 --node-rank "$node_rank"
        --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT"
        -m benchmarks.afd.comm "${workload[@]}" --execution eager --warmup 3
        --arms '{"nixlep":{"receive_layout":"compact"}}' --relay-profile-samples "$profile_samples"
        --output "$stem-relay-profile.json"
    )
else
    command=(
        python -m benchmarks.afd.screen
        --module "benchmarks.afd.$module" --repeats 4
        --nnodes "$nodes" --nproc 4 --node-rank "$node_rank"
        --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT"
        --arms "$arms" --output "$stem-$execution.json"
        -- "${options[@]}" "${workload[@]}" --execution "$execution"
    )
fi
if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
else
    exec "${command[@]}"
fi
