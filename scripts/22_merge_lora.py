"""Merge a PEFT LoRA adapter into its bf16 base, for serving with vLLM.

vLLM cannot apply LoRA to every module this adapter trains (the Gated-DeltaNet
projections among them), so the round-5 model is served merged. The merge is
checked before it is saved: next-token logits with the adapter applied and with
it folded in must pick the same token at every position. For round 5 they did,
at a maximum logit difference of 0.28 -- bf16 rounding of the folded weights.

  python scripts/22_merge_lora.py runs/r5_gx10/final ~/models/r5_merged_bf16
"""
from __future__ import annotations

import glob
import os
import shutil
import sys
import time

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

BASE = os.path.expanduser("~/models/Qwen3.5-4B")
PROBE = "Check the brake wear on FL-LDN-3781 and book pads if needed."


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    adapter, out = sys.argv[1], os.path.expanduser(sys.argv[2])
    t = time.time()
    model = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(model, adapter)
    tok = AutoTokenizer.from_pretrained(BASE)
    ids = tok(PROBE, return_tensors="pt").input_ids.cuda()
    with torch.no_grad():
        before = model(input_ids=ids).logits.float()
    model = model.merge_and_unload()
    with torch.no_grad():
        after = model(input_ids=ids).logits.float()
    agree = (before.argmax(-1) == after.argmax(-1)).float().mean().item()
    diff = (before - after).abs().max().item()
    print(f"merge check: argmax agreement {agree:.3f}, max |logit diff| {diff:.4f}")
    if agree < 1.0:
        sys.exit("merged model picks a different next token than the adapter: not saving")
    model.save_pretrained(out, safe_serialization=True)
    # tokenizer and template files from the base; the merged config is the model's own
    for f in glob.glob(BASE + "/*.json") + glob.glob(BASE + "/*.jinja"):
        name = os.path.basename(f)
        if not name.startswith("model.safetensors") and name != "config.json":
            shutil.copy(f, out)
    print(f"saved {out} ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
