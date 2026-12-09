#!/bin/bash
# Round-5 adapter evaluation on the GX10, in parallel (docs/two_tool_plan.md
# runs 4-6). Same harness, same 8-bit MLX base (pinned revision in
# ~/models/Qwen3.5-4B-8bit/REVISION, identical to the Mac's snapshot), run on
# MLX's CUDA backend instead of Metal.
#
#   scripts/18_eval_r5_gx10.sh <mlx-adapter-dir> [parallel jobs, default 1]
#
# One job per (condition, split), each under its own tag, so concurrent jobs
# never write the same summary file. Parallelism is available but does not pay
# here: one MLX-CUDA job already saturates the GB10 -- six concurrent jobs ran
# 48 items in 648 s, 13.5 s/item in aggregate, against 13 s/item for one job
# alone (2026-11-08). Each job's MLX memory is still capped so that running
# several cannot crowd the OS out of the shared pool.
# Idempotent: a job whose summary exists is skipped, so a rerun resumes.
set -uo pipefail
cd "$(dirname "$0")/.."
ADAPTER=${1:?mlx adapter dir}
P=${2:-1}
MODEL=$HOME/models/Qwen3.5-4B-8bit
export HARNESSFT_MEM_LIMIT_GB=${HARNESSFT_MEM_LIMIT_GB:-10}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# MLX's CUDA backend keeps three shape-keyed caches the agentic loop overflows:
# recorded CUDA graphs (default 400), conv plans for the linear-attention layers'
# short convolution (128), and attention plans (SDPA). Prompt and KV lengths vary
# item to item, so the defaults thrash, which first slows a job and then raises
# "Cache thrashing is happening" -- on 2026-11-08 the graph cache failed jobs
# at once and the conv cache failed three multi-call jobs at items 75-125,
# discarding their work. All three are raised, and the fatal check is turned
# off so that a cache that still fills costs speed rather than the job. Metal
# has no equivalent, which is why the Mac never hit any of this.
export MLX_CUDA_GRAPH_CACHE_SIZE=${MLX_CUDA_GRAPH_CACHE_SIZE:-4000}
export MLX_CUDA_CONV_CACHE_SIZE=${MLX_CUDA_CONV_CACHE_SIZE:-4000}
export MLX_CUDA_SDPA_CACHE_SIZE=${MLX_CUDA_SDPA_CACHE_SIZE:-4000}
export MLX_ENABLE_CACHE_THRASHING_CHECK=${MLX_ENABLE_CACHE_THRASHING_CHECK:-0}
mkdir -p results logs

jobs() {  # tag-prefix condition split loop
    for c in none full; do
        p=r5_c1; [ $c = full ] && p=r5_ft_full
        for s in test_iid test_para; do echo "$p $c $s 0"; done
        echo "$p $c test_multi 5"
        q=r5_c2; [ $c = full ] && q=r5_ft_full
        for s in test_iid_t2 test_para_t2 test_select; do echo "$q $c $s 0"; done
        for s in test_multi_t2 test_multi_cross; do echo "$q $c $s 5"; done
    done
}

run_one() {
    prefix=$1 cond=$2 split=$3 loop=$4
    tag=${prefix}__${split}
    [ -s "results/summary_$tag.json" ] && { echo "skip $tag"; return 0; }
    echo "$(date +%T) start $tag ($cond, loop $loop)"
    .venv-mlx/bin/python scripts/02_run_eval.py --model "$MODEL" --adapter "$ADAPTER" \
        --tag "$tag" --limit 180 --conditions "$cond" --splits "$split" \
        --max-tool-calls "$loop" > "logs/eval_$tag.log" 2>&1
    rc=$?
    echo "$(date +%T) end   $tag rc=$rc $(grep -a '^\[done\]' "logs/eval_$tag.log" | tail -1 | cut -c1-150)"
}
export -f run_one
export ADAPTER MODEL

# The no-schema jobs first (C1 interference, C2 selection), which are the
# round's claims; then `full` (run 6). Within each, multi-call first.
jobs | awk '{w=($2=="none"?2:0)+($4==5?1:0); print w, $0}' | sort -rn | cut -d" " -f2- |
    xargs -P "$P" -L 1 bash -c 'run_one "$@"' _
echo "$(date +%T) all jobs finished"
