"""Convert a Together (PEFT) LoRA adapter into the layout mlx_lm loads.

Together trains through PEFT, which stores adapters as

    base_model.model.model.language_model.layers.N.<mod>.lora_A.weight   [r, in]
    base_model.model.model.language_model.layers.N.<mod>.lora_B.weight   [out, r]

while mlx_lm expects

    language_model.model.layers.N.<mod>.lora_a                           [in, r]
    language_model.model.layers.N.<mod>.lora_b                           [r, out]

so each tensor is renamed and transposed. The module sets match exactly for
Qwen3.5-4B (496 tensors, 24 patterns either way, vision tower excluded on both
sides), which is what makes this a rename rather than a lossy remap.

Scaling does NOT carry across as-is. mlx_lm's LoRALinear uses `scale` as the raw
multiplier -- `return y + (self.scale * z)` -- while PEFT (use_rslora false)
applies lora_alpha/r. With alpha 16 and r 16 that is 1.0, so writing mlx's scale
as alpha would apply the delta 16x too strongly; the model then emits no tool
calls at all, in either prompt condition, which reads exactly like a failed
fine-tune rather than a broken conversion.

  ./.venv/bin/python scripts/13_peft_to_mlx.py <peft_dir> <out_dir>
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors import safe_open

PEFT_PREFIX = "base_model.model.model.language_model.layers."
MLX_PREFIX = "language_model.model.layers."


def convert_key(key: str) -> str:
    if not key.startswith(PEFT_PREFIX):
        raise ValueError(f"unexpected key layout: {key}")
    body = key[len(PEFT_PREFIX):]
    if body.endswith(".lora_A.weight"):
        body = body[: -len(".lora_A.weight")] + ".lora_a"
    elif body.endswith(".lora_B.weight"):
        body = body[: -len(".lora_B.weight")] + ".lora_b"
    else:
        raise ValueError(f"neither lora_A nor lora_B: {key}")
    return MLX_PREFIX + body


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)

    peft_cfg = json.loads((src / "adapter_config.json").read_text())
    r = peft_cfg["r"]
    alpha = peft_cfg["lora_alpha"]
    if peft_cfg.get("use_rslora"):
        raise NotImplementedError("rsLoRA scales by alpha/sqrt(r); not handled here")
    # PEFT's effective multiplier, expressed in the units mlx_lm applies directly.
    mlx_scale = alpha / r

    out: dict[str, mx.array] = {}
    with safe_open(src / "adapter_model.safetensors", "numpy") as f:
        for key in f.keys():
            arr = np.asarray(f.get_tensor(key))
            if arr.ndim != 2:
                raise ValueError(f"{key}: expected 2-D, got {arr.shape}")
            # PEFT stores both factors transposed relative to mlx_lm.
            out[convert_key(key)] = mx.array(arr.T.astype(np.float32))

    # Shape sanity: every lora_a must be [in, r] and its lora_b [r, out].
    for name, tensor in out.items():
        if name.endswith(".lora_a") and tensor.shape[1] != r:
            raise ValueError(f"{name}: rank {tensor.shape[1]} != {r}")
        if name.endswith(".lora_b") and tensor.shape[0] != r:
            raise ValueError(f"{name}: rank {tensor.shape[0]} != {r}")

    mx.save_safetensors(str(dst / "adapters.safetensors"), out)

    # mlx_lm reads its own config, not PEFT's, to rebuild the adapter modules.
    (dst / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora",
        "num_layers": len({k.split(".")[3] for k in out}),
        "lora_parameters": {"rank": r, "scale": mlx_scale, "dropout": 0.0},
    }, indent=2))

    # The tokenizer travelled with the adapter; keep it beside the weights so the
    # provenance of the chat template is visible if serving output ever disagrees
    # with the local base.
    for extra in ("chat_template.jinja", "tokenizer_config.json"):
        if (src / extra).exists():
            shutil.copy2(src / extra, dst / extra)

    print(f"[write] {dst}/adapters.safetensors  ({len(out)} tensors, rank {r}, alpha {alpha})")


if __name__ == "__main__":
    main()
