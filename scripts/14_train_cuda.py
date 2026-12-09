"""LoRA fine-tune on a CUDA box (the GX10), reproducing the round-4 Together recipe.

Rounds 3-4 trained on Together; round 5's C1 claim compares the round-4 adapter
against the round-5 one, so a change of trainer must not also be a change of
recipe. Everything Together decided for us is reproduced here explicitly:

  hyperparameters   copied from PLAN in 12_train_together.py: lr 1e-4 cosine,
                    warmup_ratio 100/1580, LoRA r16 / alpha16 / dropout 0.05,
                    seed 17, AdamW with Together's defaults (weight_decay 0,
                    max_grad_norm 1.0).
  modules           the 248 linear modules round 4's adapter actually holds --
                    linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj},
                    self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj in every
                    language-model layer, vision tower excluded. Asserted, not
                    assumed: a different count aborts before the first step.
  loss              every assistant turn, nothing else (train_on_inputs=False):
                    from after "<|im_start|>assistant\\n" through "<|im_end|>".
  update size       Together packs records into 4096-token rows, 8 rows per
                    optimizer update, which is what makes an epoch ~137 updates
                    on this corpus. Here records are binned the same way so each
                    update sees the same ~32k tokens and the step count matches,
                    but every record is run as its own sequence. Physically packing
                    them would let a record attend to its neighbours -- and in the
                    24 Gated-DeltaNet layers, carry recurrent state across the
                    boundary -- which Together's masking may or may not prevent.
                    Loss is the token mean over the whole update.

Logits are computed only at supervised positions. The vocab is 248k, so full
logits for an 8k-token micro-batch would be ~8 GB of fp32 on their own.

The saved adapter is plain PEFT, keyed base_model.model.model.language_model...,
which is exactly what 13_peft_to_mlx.py converts for evaluation on the Mac.

  python scripts/14_train_cuda.py --run-name r5_gx10 --epochs 3
  python scripts/14_train_cuda.py --run-name smoke --max-updates 8   # smoke test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path

# Every micro-batch has a different padded length, and the default caching
# allocator keeps a separate block per size: the 2026-11-07 smoke test held
# 39 GB reserved for 16.8 GB allocated, growing ~7 GB per update. On the GB10
# that reservation is taken from the same pool as the OS. Expandable segments
# let freed blocks be reused across sizes. Must be set before torch loads CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

PLAN = dict(
    learning_rate=1.0e-4,
    warmup_ratio=100 / 1580,
    lora_r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    weight_decay=0.0,
    max_grad_norm=1.0,
    pack_len=4096,
    rows_per_update=8,
    seed=17,
)

TARGET_RE = (r".*language_model\.layers\.\d+\.("
             r"linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
             r"|self_attn\.(q_proj|k_proj|v_proj|o_proj)"
             r"|mlp\.(gate_proj|up_proj|down_proj))")
EXPECTED_LORA_MODULES = 248  # what adapters/schema_internalized_r4_together holds

ASSISTANT_OPEN = "<|im_start|>assistant\n"
TURN_CLOSE = "<|im_end|>"


def encode(tok, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Token ids and a 0/1 supervision mask covering every assistant turn."""
    text = tok.apply_chat_template(messages, tokenize=False)
    spans, pos = [], 0
    while (start := text.find(ASSISTANT_OPEN, pos)) != -1:
        body = start + len(ASSISTANT_OPEN)
        end = text.find(TURN_CLOSE, body)
        if end == -1:
            raise ValueError("unterminated assistant turn")
        spans.append((body, end + len(TURN_CLOSE)))
        pos = end
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    mask = [int(any(a <= s and e <= b for a, b in spans) and e > s)
            for s, e in enc["offset_mapping"]]
    return enc["input_ids"], mask


def plan_updates(lengths: list[int], order: list[int]) -> list[list[int]]:
    """Group records into updates the way 4096 x 8 packing would."""
    updates, rows, row_fill = [], [[]], 0
    for i in order:
        if row_fill + lengths[i] > PLAN["pack_len"] and rows[-1]:
            if len(rows) == PLAN["rows_per_update"]:
                updates.append([j for r in rows for j in r])
                rows = []
            rows.append([])
            row_fill = 0
        rows[-1].append(i)
        row_fill += lengths[i]
    if any(rows):
        updates.append([j for r in rows for j in r])
    return updates


def micro_batches(idx: list[int], lengths: list[int], budget: int) -> list[list[int]]:
    """Split one update into padded micro-batches of at most `budget` tokens."""
    idx = sorted(idx, key=lambda i: lengths[i])
    out, cur = [], []
    for i in idx:
        if cur and lengths[i] * (len(cur) + 1) > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", default=str(ROOT / "data" / "train.jsonl"))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-updates", type=int, default=None,
                    help="stop after N updates (smoke tests); the LR schedule is "
                         "still sized for the full run")
    ap.add_argument("--micro-tokens", type=int, default=8192,
                    help="padded tokens per forward pass; memory, not math")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--save-every", type=int, default=10,
                    help="write a resume point every N updates (~9 min at 4k micro-batches)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from runs/<run-name>/resume if it exists")
    ap.add_argument("--mem-cap-gb", type=float, default=None,
                    help="hard cap on CUDA memory: the job raises OOM at this size "
                         "instead of exhausting the pool the OS shares")
    ap.add_argument("--n-checkpoints", type=int, default=4)
    ap.add_argument("--seed", type=int, default=PLAN["seed"])
    args = ap.parse_args()

    out_dir = ROOT / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mem_cap_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_cap_gb * 2**30 / total))
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    records = [json.loads(line) for line in open(args.data)]
    t0 = time.time()
    encoded = [encode(tok, r["messages"]) for r in records]
    lengths = [len(ids) for ids, _ in encoded]
    n_sup = sum(sum(m) for _, m in encoded)
    if any(sum(m) == 0 for _, m in encoded):
        raise SystemExit("a record has no supervised tokens -- check the template")
    print(f"[data] {len(records)} records  {sum(lengths):,} tokens  "
          f"{n_sup:,} supervised  max {max(lengths)}  ({time.time() - t0:.0f}s)")

    epochs = []
    for _ in range(args.epochs):
        order = list(range(len(records)))
        random.shuffle(order)
        epochs.append(plan_updates(lengths, order))
    total = sum(len(e) for e in epochs)
    # Fingerprint of the exact update order. A resumed run rebuilds the plan from
    # the seed and must land on the same one, or it would continue on a different
    # schedule while reporting itself as the same run.
    plan_hash = hashlib.sha256(json.dumps(epochs).encode()).hexdigest()[:16]
    warmup = max(1, round(total * PLAN["warmup_ratio"]))
    ckpt_every = math.ceil(total / args.n_checkpoints)
    print(f"[plan] {len(epochs[0])} updates/epoch x {args.epochs} = {total} updates, "
          f"warmup {warmup}, checkpoint every {ckpt_every}, plan {plan_hash}")

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0})
    # The GB10 shares one memory pool between GPU and OS; report both after load.
    avail = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1])
    print(f"[mem] after load: cuda {torch.cuda.memory_allocated() / 2**30:.1f} GB, "
          f"system available {avail / 2**20:.1f} GB", flush=True)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=PLAN["lora_r"], lora_alpha=PLAN["lora_alpha"], lora_dropout=PLAN["lora_dropout"],
        target_modules=TARGET_RE, bias="none"))
    n_mod = sum(1 for n, _ in model.named_modules() if n.endswith(".lora_A"))
    if n_mod != EXPECTED_LORA_MODULES:
        raise SystemExit(f"{n_mod} LoRA modules, round 4 had {EXPECTED_LORA_MODULES}")
    model.print_trainable_parameters()
    base = model.get_base_model()
    lm_head = base.lm_head

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=PLAN["learning_rate"],
                            weight_decay=PLAN["weight_decay"], fused=True)

    def lr_at(step: int) -> float:
        if step < warmup:
            return PLAN["learning_rate"] * (step + 1) / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return PLAN["learning_rate"] * 0.5 * (1 + math.cos(math.pi * prog))

    resume_dir = out_dir / "resume"

    def save_resume(step: int) -> None:
        """Everything the run's state consists of: adapter, optimizer, step, RNG.

        A resumed run continues from exactly this state. It does not reproduce the
        uninterrupted run bit-for-bit, because neither does an uninterrupted rerun:
        the backward kernels are not deterministic, and two identical launches
        already differ by ~3e-4 in loss from update 2 on (smoke vs r5_gx10,
        2026-11-07). Continuation is therefore checked to within that noise.

        Written to a sibling directory and swapped in by rename, so a crash mid-save
        leaves the previous resume point intact rather than a half-written one.
        """
        tmp = out_dir / "resume.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(tmp)
        torch.save({"step": step, "plan_hash": plan_hash, "opt": opt.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state()}, tmp / "state.pt")
        os.sync()
        old = out_dir / "resume.old"
        shutil.rmtree(old, ignore_errors=True)
        if resume_dir.exists():
            resume_dir.rename(old)
        tmp.rename(resume_dir)
        shutil.rmtree(old, ignore_errors=True)
        os.sync()

    start_step = 0
    if args.resume and (resume_dir / "state.pt").exists():
        state = torch.load(resume_dir / "state.pt", weights_only=False)
        if state["plan_hash"] != plan_hash:
            raise SystemExit(f"resume point was made for plan {state['plan_hash']}, "
                             f"this run builds {plan_hash}: different data, seed or epochs")
        set_peft_model_state_dict(model, load_file(resume_dir / "adapter_model.safetensors"))
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start_step = state["step"]
        print(f"[resume] continuing from update {start_step}/{total}", flush=True)

    pad = tok.pad_token_id
    log = open(out_dir / "log.jsonl", "a")
    json.dump({"args": vars(args), "plan": PLAN, "total_updates": total,
               "plan_hash": plan_hash, "start_step": start_step}, log)
    log.write("\n")
    torch.cuda.reset_peak_memory_stats()
    model.train()
    step = 0
    run_t0 = time.time()
    for ep, updates in enumerate(epochs):
        for upd in updates:
            if args.max_updates is not None and step >= args.max_updates:
                break
            if step < start_step:  # already trained before the interruption
                step += 1
                continue
            t_upd = time.time()
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            upd_sup = sum(sum(encoded[i][1]) for i in upd)
            loss_sum = 0.0
            for mb in micro_batches(upd, lengths, args.micro_tokens):
                L = max(lengths[i] for i in mb)
                ids = torch.full((len(mb), L), pad, dtype=torch.long)
                am = torch.zeros((len(mb), L), dtype=torch.long)
                sup = torch.zeros((len(mb), L), dtype=torch.bool)
                for r, i in enumerate(mb):
                    x, m = encoded[i]
                    ids[r, :len(x)] = torch.tensor(x)
                    am[r, :len(x)] = 1
                    sup[r, :len(x)] = torch.tensor(m, dtype=torch.bool)
                ids, am, sup = ids.cuda(), am.cuda(), sup.cuda()
                hidden = base.model(input_ids=ids, attention_mask=am).last_hidden_state
                # position t predicts token t+1: supervise t+1, read hidden at t
                tgt_mask = sup[:, 1:]
                h = hidden[:, :-1][tgt_mask]
                y = ids[:, 1:][tgt_mask]
                logits = lm_head(h).float()
                loss = torch.nn.functional.cross_entropy(logits, y, reduction="sum")
                (loss / upd_sup).backward()
                loss_sum += loss.item()
            gnorm = torch.nn.utils.clip_grad_norm_(params, PLAN["max_grad_norm"]).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "epoch": ep, "loss": round(loss_sum / upd_sup, 5),
                   "lr": lr_at(step - 1), "grad_norm": round(gnorm, 4),
                   "records": len(upd), "tokens": sum(lengths[i] for i in upd),
                   "sec": round(time.time() - t_upd, 2),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                   "reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"[{step:4d}/{total}] loss {rec['loss']:.4f}  lr {rec['lr']:.2e}  "
                  f"gn {rec['grad_norm']:.2f}  {rec['sec']:.1f}s  peak {rec['peak_gb']}GB  "
                  f"reserved {rec['reserved_gb']}GB",
                  flush=True)
            if step % ckpt_every == 0 and step < total:
                model.save_pretrained(out_dir / f"step_{step:04d}")
            if step % args.save_every == 0 and step < total:
                save_resume(step)
    model.save_pretrained(out_dir / "final")
    tok.save_pretrained(out_dir / "final")
    print(f"[done] {step} updates in {(time.time() - run_t0) / 60:.1f} min -> {out_dir / 'final'}")


if __name__ == "__main__":
    main()
