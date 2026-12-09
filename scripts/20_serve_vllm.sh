#!/bin/bash
# Serve the merged round-5 model with vLLM for batched evaluation on the GX10.
#
#   scripts/20_serve_vllm.sh [model dir, default ~/models/r5_merged_bf16] [served name, default r5]
#
# The model is the round-5 LoRA merged into the bf16 base it was trained on
# (merge checked: next-token argmax identical at every position, max logit
# difference 0.28, bf16 rounding). This is NOT the 8-bit MLX base every earlier
# round was scored on -- the precision and the engine both differ, and the
# round-5 numbers are reported with that stated.
#
# The harness talks to it through FireworksRuntime with HARNESSFT_API_URL set,
# rendering prompts locally with the same chat template as the MLX path and
# parsing tool calls from raw text, so prompts are byte-identical across
# engines. Batch-1 MLX decoding reached ~27 output tok/s; batching is the point.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:-$HOME/models/r5_merged_bf16}
NAME=${2:-r5}
mkdir -p logs
# FlashInfer JIT-compiles kernels for the GB10 (sm_121) on first start, which
# shells out to `ninja` and `nvcc`. The venv ships ninja but is not activated
# here, so without this the engine dies at startup with "No such file: ninja".
export PATH="$PWD/.venv-vllm/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
# The KV cache is sized explicitly rather than profiled. vLLM infers it by
# measuring free GPU memory before and after loading, and asserts that free
# memory only fell; on unified memory it moves with everything else on the
# machine, and startup died on "initial free 72.97 GiB, current 95.61 GiB".
# Only the 8 full-attention layers keep per-token KV (~32 KB/token in bf16), so
# 16 GB holds 310,613 tokens as vLLM counts them -- 37.9 concurrent 8k-token
# sequences, far more than this eval ever has in flight.
exec .venv-vllm/bin/vllm serve "$MODEL" \
    --served-model-name "$NAME" \
    --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 \
    --max-model-len 8192 \
    --kv-cache-memory-bytes 16G \
    --max-num-seqs 64 \
    --enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' \
    --seed 0
