#!/usr/bin/env bash
# Fine-tune the schema-internalized adapter.
#
# Runs through scripts/03_train.py rather than `python -m mlx_lm lora` so the
# MLX memory ceiling is installed first; without it MLX will allocate past the
# GPU's recommended working set and swap the machine. Override the ceiling with
# HARNESSFT_MEM_LIMIT_GB or HARNESSFT_MEM_FRACTION.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p adapters results

# Refuse to start alongside another run. Two trainers cannot share this
# machine's GPU working set: the second one dies with a Metal
# kIOGPUCommandBufferCallbackErrorOutOfMemory, often during the first
# validation pass and at a deceptively low reported peak, because the memory
# it cannot get is held by the other process and never shows up in its own
# accounting. A killed run also takes a few seconds to release its Metal
# allocations, so this catches "kill && restart" issued too quickly.
if existing=$(pgrep -f "scripts/03_train.py"); then
  echo "error: training already running (pid: $(echo $existing | tr '\n' ' '))" >&2
  echo "       wait for it to exit, or: kill $(echo $existing | tr '\n' ' ')" >&2
  echo "       then re-run once 'pgrep -f scripts/03_train.py' prints nothing." >&2
  exit 1
fi

# Keep the previous run's log; tee would otherwise truncate it.
if [[ -s results/log_train.txt ]]; then
  mv results/log_train.txt "results/log_train.$(date +%Y%m%d-%H%M%S).txt"
fi
exec ./.venv/bin/python scripts/03_train.py --config configs_lora.yaml 2>&1 | tee results/log_train.txt
