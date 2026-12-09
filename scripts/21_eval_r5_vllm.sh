#!/bin/bash
# Round-5 evaluation against a local vLLM server (scripts/20_serve_vllm.sh),
# docs/two_tool_plan.md runs 4-6. Same 16 jobs as 18_eval_r5_gx10.sh, tagged
# r5v_* so they never mix with the MLX results.
#
#   scripts/21_eval_r5_vllm.sh [parallel jobs, default 4] [workers per job, default 16]
#
#   TAGP=r5c SERVED=r5c scripts/21_eval_r5_vllm.sh   # the 1,160-update control
#
# Prompts are rendered by the harness with the pinned 8-bit snapshot's
# tokenizer and chat template -- the ones every MLX run used; 960 rendered
# prompts tokenize identically under the served model's tokenizer -- and tool
# calls are parsed from raw text, so only the engine and the weights' precision
# (bf16 merged, not 8-bit) differ from the MLX path. On test_iid the two agree
# on 179 of 180 items, and vLLM takes 28 s where MLX took 508.
# Idempotent: a job whose summary exists is skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
P=${1:-4}
W=${2:-16}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HARNESSFT_API_URL=${HARNESSFT_API_URL:-http://127.0.0.1:8000/v1/completions}
export HARNESSFT_TOKENIZER=${HARNESSFT_TOKENIZER:-$HOME/models/Qwen3.5-4B-8bit}
# tag prefix and served model name, so a second model's results never mix with
# the first's: r5v = round 5 (435 updates), r5c = the 1,160-update control
export TAGP=${TAGP:-r5v} SERVED=${SERVED:-r5}
export W
mkdir -p results logs
curl -sf -o /dev/null "${HARNESSFT_API_URL%/v1/completions}/health" \
    || { echo "vLLM server not healthy at $HARNESSFT_API_URL"; exit 1; }

jobs() {
    for c in none full; do
        p=${TAGP}_c1; [ $c = full ] && p=${TAGP}_ft_full
        for s in test_iid test_para; do echo "$p $c $s 0"; done
        echo "$p $c test_multi 5"
        q=${TAGP}_c2; [ $c = full ] && q=${TAGP}_ft_full
        for s in test_iid_t2 test_para_t2 test_select; do echo "$q $c $s 0"; done
        for s in test_multi_t2 test_multi_cross; do echo "$q $c $s 5"; done
    done
}

run_one() {
    prefix=$1 cond=$2 split=$3 loop=$4
    tag=${prefix}__${split}
    [ -s "results/summary_$tag.json" ] && { echo "skip $tag"; return 0; }
    echo "$(date +%T) start $tag ($cond, loop $loop)"
    .venv-mlx/bin/python scripts/02_run_eval.py --backend vllm --model "$SERVED" \
        --tag "$tag" --limit 180 --conditions "$cond" --splits "$split" \
        --max-tool-calls "$loop" --workers "$W" > "logs/eval_$tag.log" 2>&1
    rc=$?
    echo "$(date +%T) end   $tag rc=$rc $(grep -a '^\[done\]' "logs/eval_$tag.log" | tail -1 | cut -c1-150)"
}
export -f run_one

# longest first: multi-call under `full`, then the rest
jobs | awk '{w=($4==5?2:0)+($2=="full"?1:0); print w, $0}' | sort -rn | cut -d" " -f2- |
    xargs -P "$P" -L 1 bash -c 'run_one "$@"' _
echo "$(date +%T) all jobs finished"
