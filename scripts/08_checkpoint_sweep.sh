#!/usr/bin/env bash
# Evaluate saved LoRA checkpoints under the `none` condition, to find where
# generalization peaks.
#
# The question this answers: validation loss goes flat at ~1,600 (Figure 1), but
# flat loss does not mean training stopped changing the model. If the extra
# iterations were spent memorising surface forms, then `test_para` accuracy peaks
# somewhere before the end and then declines, while `test_iid` keeps climbing.
# Validation loss cannot see that -- only these two splits can, and only by
# comparing checkpoints.
#
# No retraining is needed: mlx-lm already saved a checkpoint every 500 iterations.
#
#   ./scripts/08_checkpoint_sweep.sh                 # default sweep: 1000..4000
#   ./scripts/08_checkpoint_sweep.sh 1500 2000 2500  # only these iterations
#   LIMIT=90 ./scripts/08_checkpoint_sweep.sh        # faster, noisier
#
# Runs strictly one at a time. Two evals on one GPU halve each other's speed for
# no net gain, and two *trainings* exhaust the working set outright.
set -euo pipefail
cd "$(dirname "$0")/.."

LIMIT="${LIMIT:-180}"
ITERS=("$@")
if [[ ${#ITERS[@]} -eq 0 ]]; then ITERS=(1000 1500 2000 2500 3000 3500 4000); fi

SRC=adapters/schema_internalized
WORK=adapters/_sweep
mkdir -p "$WORK" results

echo "sweep: ${ITERS[*]}  (limit=$LIMIT per split, ~25 min per checkpoint)"
echo "final adapter (4428) is already evaluated as tag 'ft' -- not repeated."
echo

for it in "${ITERS[@]}"; do
  ckpt=$(printf "%s/%07d_adapters.safetensors" "$SRC" "$it")
  if [[ ! -f "$ckpt" ]]; then
    echo "!! no checkpoint at iteration $it -- skipping ($ckpt)" >&2
    continue
  fi
  tag=$(printf "ft%04d" "$it")
  if [[ -f "results/summary_${tag}.json" ]]; then
    echo "== $tag already evaluated, skipping"
    continue
  fi

  # mlx_lm.load wants a directory holding adapters.safetensors + the config.
  # Symlink the weights rather than copying: 130 MB each adds up over a sweep.
  dir="$WORK/$tag"
  mkdir -p "$dir"
  cp -f "$SRC/adapter_config.json" "$dir/adapter_config.json"
  ln -sf "$(cd "$SRC" && pwd)/$(basename "$ckpt")" "$dir/adapters.safetensors"

  echo "== $tag  (iteration $it)"
  caffeinate -i ./.venv/bin/python scripts/02_run_eval.py \
      --tag "$tag" --limit "$LIMIT" \
      --adapter "$dir" \
      --conditions none --splits test_iid test_para --max-tool-calls 0 \
      2>&1 | tee "results/log_${tag}_eval.txt" | grep -a --line-buffered -E "^\[done\]|^\[load\]|it/s\)"
  echo
done

echo "sweep complete. Build the comparison with:"
echo "  ./.venv/bin/python scripts/09_sweep_report.py"
