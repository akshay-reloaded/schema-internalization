#!/bin/bash
# Round-5 evaluation runs (docs/two_tool_plan.md section 6), against the same
# 8-bit MLX base as every earlier round.
#
#   scripts/16_eval_r5.sh pre            runs 1-3: need no round-5 adapter
#   scripts/16_eval_r5.sh post <adapter> runs 4-6: the round-5 adapter
#
# Single-call splits score the first turn only (--max-tool-calls 0), exactly as
# sections 6.1-6.11 did; multi-call splits need the agentic loop (5 calls).
# The round-4 adapter is re-scored here rather than reusing its September
# numbers: the harness's dispatch and the scorer both changed for round 5, and
# C1 is only a measurement if both adapters pass through the same code.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=./.venv/bin/python
LIMIT=${LIMIT:-180}
T1_SINGLE="test_iid test_para"
T1_MULTI="test_multi"
T2_SINGLE="test_iid_t2 test_para_t2 test_select"
T2_MULTI="test_multi_t2 test_multi_cross"
R4=adapters/schema_internalized_r4_together

ev() {  # tag adapter|- conditions splits loop
    local tag=$1 adapter=$2 conds=$3 splits=$4 loop=$5
    # Idempotent: a run whose summary already exists is skipped, so the queue
    # can simply be restarted after the Mac sleeps or reboots mid-way.
    if [ -s "results/summary_$tag.json" ]; then echo "=== skip $tag (summary exists)"; return; fi
    # ${a[@]+...}: macOS bash 3.2 treats an empty array as unset under `set -u`
    local a=(); [ "$adapter" != - ] && a=(--adapter "$adapter")
    echo "=== $(date +%T) $tag | $conds | $splits | loop $loop"
    $PY scripts/02_run_eval.py --tag "$tag" --limit "$LIMIT" ${a[@]+"${a[@]}"} \
        --conditions $conds --splits $splits --max-tool-calls "$loop"
}

case ${1:-} in
pre)
    # run 3, C1 control: the one-tool adapter on tool-1 splits, no schema
    ev r5_c1_r4 "$R4" none "$T1_SINGLE" 0
    ev r5_c1_r4_multi "$R4" none "$T1_MULTI" 5
    # runs 1-2: production (both schemas) and oracle-retrieval baselines
    ev r5_base - "full full_one" "$T1_SINGLE $T2_SINGLE" 0
    ev r5_base_multi - "full full_one" "$T1_MULTI $T2_MULTI" 5
    ;;
post)
    R5=${2:?adapter path}
    # run 4, C1: the two-tool adapter on the same tool-1 items, no schema
    ev r5_c1_r5 "$R5" none "$T1_SINGLE" 0
    ev r5_c1_r5_multi "$R5" none "$T1_MULTI" 5
    # run 5, C2: tool 2 and selection, no schema
    ev r5_c2 "$R5" none "$T2_SINGLE" 0
    ev r5_c2_multi "$R5" none "$T2_MULTI" 5
    # run 6: does the schema-in-context result (section 6.5) hold with two tools
    ev r5_ft_full "$R5" full "$T1_SINGLE $T2_SINGLE" 0
    ev r5_ft_full_multi "$R5" full "$T1_MULTI $T2_MULTI" 5
    ;;
*) echo "usage: $0 pre | post <adapter>"; exit 2 ;;
esac
echo "=== $(date +%T) finished $1"
