"""Where one training micro-batch spends its GPU time.

Builds the round-5 training setup exactly as 14_train_cuda.py does (bf16 base,
the same 248 LoRA modules, assistant-only loss, logits at supervised positions
only), takes one real micro-batch from the round-5 plan, and runs it forward and
backward under torch.profiler. Kernels are grouped into what they belong to, so
the answer to "why is a GB10 at 96% busy and 56 W" is a table rather than a guess.

Safe to run beside a training job: the process caps its own CUDA memory
(--mem-cap-gb, default 25) and fails rather than pushing the shared pool toward
the training watchdog's floor.

  python scripts/24_profile_step.py --micro-tokens 2048
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("t", ROOT / "scripts" / "14_train_cuda.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

GROUPS = [  # first match wins; patterns are on kernel names
    ("linear-attn (fla / GDN)", r"chunk|gated_delta|fla|delta_rule|fused_recurrent|l2norm|solve_tril|wy_|kkt"),
    ("short conv (linear-attn)", r"conv"),
    ("full attention (sdpa)", r"flash|fmha|sdpa|attention|softmax"),
    ("matmul (GEMM)", r"gemm|cutlass|cublas|sm\d+_xmma|nvjet|matmul|wgmma|hmma"),
    ("norms", r"norm|rms"),
    ("elementwise / copy / cast", r"elementwise|vectorized|copy|cast|fill|unrolled|reduce|index|cat|where|mul|add"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--micro-tokens", type=int, default=2048)
    ap.add_argument("--mem-cap-gb", type=float, default=25.0)
    ap.add_argument("--autocast", action="store_true",
                    help="run the forward under bf16 autocast: LoRA matmuls on tensor "
                         "cores instead of float32 SIMT, as HF Trainer does with bf16=True")
    ap.add_argument("--out", default=str(ROOT / "runs" / "profile_step.json"))
    a = ap.parse_args()

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(a.mem_cap_gb * 2**30 / total)

    tok = AutoTokenizer.from_pretrained(str(Path.home() / "models" / "Qwen3.5-4B"))
    recs = [json.loads(l) for l in open(ROOT / "data" / "train.jsonl")]
    random.seed(17)
    order = list(range(len(recs)))
    random.shuffle(order)
    enc = {i: T.encode(tok, recs[i]["messages"]) for i in order[:400]}
    lengths = {i: len(v[0]) for i, v in enc.items()}
    L = [lengths.get(i, 10**9) for i in range(len(recs))]
    upd = T.plan_updates(L, order[:400])[0]
    mbs = T.micro_batches(upd, L, a.micro_tokens)

    model = AutoModelForImageTextToText.from_pretrained(
        str(Path.home() / "models" / "Qwen3.5-4B"), dtype=torch.bfloat16, device_map={"": 0})
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=16, lora_dropout=0.05, target_modules=T.TARGET_RE, bias="none"))
    base = model.get_base_model()
    pad = tok.pad_token_id

    def step(mb):
        Lm = max(lengths[i] for i in mb)
        ids = torch.full((len(mb), Lm), pad, dtype=torch.long)
        am = torch.zeros((len(mb), Lm), dtype=torch.long)
        sup = torch.zeros((len(mb), Lm), dtype=torch.bool)
        for r, i in enumerate(mb):
            x, m = enc[i]
            ids[r, :len(x)] = torch.tensor(x)
            am[r, :len(x)] = 1
            sup[r, :len(x)] = torch.tensor(m, dtype=torch.bool)
        ids, am, sup = ids.cuda(), am.cuda(), sup.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.autocast):
            h = base.model(input_ids=ids, attention_mask=am).last_hidden_state
            tm = sup[:, 1:]
            logits = base.lm_head(h[:, :-1][tm])
        loss = torch.nn.functional.cross_entropy(logits.float(), ids[:, 1:][tm], reduction="sum")
        loss.backward()
        return int(am.sum()), int(ids.numel())

    mb = max(mbs, key=lambda m: sum(lengths[i] for i in m))
    step(mb)  # warmup: Triton autotune and compile happen here, not in the profile
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA,
                                            torch.profiler.ProfilerActivity.CPU]) as prof:
        t0 = time.time()
        real, padded = step(mb)
        torch.cuda.synchronize()
        wall = time.time() - t0

    rows = []
    for e in prof.key_averages():
        dev = getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)
        if dev and e.device_type == torch.autograd.DeviceType.CUDA:
            rows.append((e.key, dev / 1e3, e.count))
    gpu_ms = sum(r[1] for r in rows)
    groups = defaultdict(float)
    for name, ms, _ in rows:
        g = next((g for g, pat in GROUPS if re.search(pat, name, re.I)), "other")
        groups[g] += ms
    params = sum(p.numel() for p in base.parameters())
    flops = 4 * params * real  # fwd 2NT + activation-grad 2NT; frozen weights get no weight-grad
    print(f"micro-batch: {len(mb)} records, {real} real / {padded} padded tokens; "
          f"wall {wall:.2f}s, GPU kernel time {gpu_ms/1e3:.2f}s; "
          f"~{flops/wall/1e12:.1f} TFLOP/s achieved (4NT estimate)")
    print("\n| where | GPU ms | share |\n|---|---|---|")
    for g, ms in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"| {g} | {ms:.0f} | {100*ms/gpu_ms:.1f}% |")
    print("\ntop kernels:")
    for name, ms, c in sorted(rows, key=lambda r: -r[1])[:18]:
        print(f"  {ms:8.1f} ms  x{c:<5d} {name[:110]}")
    Path(a.out).write_text(json.dumps({"wall_s": wall, "gpu_ms": gpu_ms, "groups": groups,
                                       "top": sorted(rows, key=lambda r: -r[1])[:40]}, indent=1))


if __name__ == "__main__":
    main()
