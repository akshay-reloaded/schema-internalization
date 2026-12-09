"""Fine-tune the schema-internalized adapter on Together, mirroring configs_lora.yaml.

Local MLX training cannot run this corpus: peak memory grows to fill whatever GPU
working set it is given (15.97 GB against a 16 GB ceiling, 19.86 GB against 20 GB)
and OOMs either way, and every max_seq_length that fits also truncates prompts past
the point where the supervised span survives -- which trains to NaN rather than
failing loudly. See results/log_train.*.txt.

Qwen3.5-4B is not in Together's catalog, so this uses their bring-your-own-model
path: `model` names a catalog model of the same architecture and size, used only
for infrastructure configuration, while `from_hf_model` is what actually gets
fine-tuned.

Nothing here spends money without --launch. The default prints the resolved plan
and exits; --estimate asks Together to price it first.

  ./.venv/bin/python scripts/12_train_together.py                 # plan only
  ./.venv/bin/python scripts/12_train_together.py --list-models   # find catalog base
  ./.venv/bin/python scripts/12_train_together.py --estimate      # upload + price
  ./.venv/bin/python scripts/12_train_together.py --launch        # actually train
  ./.venv/bin/python scripts/12_train_together.py --watch <job-id>
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "together"

# --- configs_lora.yaml, translated -------------------------------------------
#
# Only the parameters whose meaning changes across trainers are commented; the
# rest are copied straight across.
#
#   mask_prompt: true          -> train_on_inputs=False. Same thing under a
#                                 different name: loss on assistant turns only.
#                                 Together's default is "auto", which would
#                                 supervise the user's request as well.
#   (no local equivalent)      -> packing=True. Together bills padded tokens, and
#                                 its floor for max_seq_length on this model is
#                                 4096. Unpacked, 6322 records each pad to 4096 =
#                                 25.9M billed tokens ($13.19) for 1.8M tokens of
#                                 content, and the job is refused on credit limit.
#                                 Packed, billing matches content. The local
#                                 trainer does not pack, so this is a real
#                                 divergence: it relies on Together masking across
#                                 packed record boundaries.
#   batch_size 1 + accum 4     -> batch_size=8. The local split existed purely to
#                                 fit 24 GB of unified memory; what matters to the
#                                 optimiser is the effective batch. That was 4
#                                 locally, but Together rejects anything under 8
#                                 for this model.
#   max_seq_length 1024        -> 4096, Together's floor. Nothing truncates (the
#                                 longest record is 982 tokens), which also removes
#                                 the zero-supervised-span NaN that every locally
#                                 viable cap produced. Leaving this at the model
#                                 maximum of 131072 instead collapses the corpus
#                                 into 21 optimizer steps -- see job
#                                 ft-4543b5a7-7941, which ended at loss 1.221.
#   iters 6322 = 1.00 epoch    -> n_epochs=10. Packing trades steps for sequence
#                                 length: at 4096 x batch 8 an epoch is only ~54
#                                 optimizer steps, against the 1580 the local
#                                 cosine schedule was sized for. Round 3 ran 4
#                                 epochs = 216 updates and lost restraint entirely
#                                 (call_rate 1.000); SS6.7 puts the restraint burst
#                                 at optimizer updates 375-500, which 216 never
#                                 reached. Ten epochs gives ~540 updates, past the
#                                 window. 17.6M tokens at $0.50/M is ~$8.81, above
#                                 the $4.00 minimum charge that covered round 3.
#   learning_rate 1.0e-4       -> unchanged, but note Together's default is 1e-5;
#                                 leaving it defaulted is what flattened the first
#                                 run's loss curve.
#   warmup 100 of 1580 steps   -> warmup_ratio 0.063.
#   scale 16.0                 -> lora_alpha=16.
#   steps_per_eval 400         -> n_evals=0. Evaluation happens locally through
#                                 02_run_eval.py against the downloaded adapter
#                                 (scripts/13_peft_to_mlx.py), so no validation
#                                 file is uploaded.
#   save_every 500             -> n_checkpoints=4, enough for 08_checkpoint_sweep.
PLAN = dict(
    n_epochs=10,
    max_seq_length=4096,
    batch_size=8,
    gradient_accumulation_steps=1,
    learning_rate=1.0e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=100 / 1580,
    train_on_inputs=False,
    packing=True,
    lora=True,
    lora_r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    lora_trainable_modules="all-linear",
    n_evals=0,
    n_checkpoints=4,
    random_seed=17,
    suffix="schema-internalized-r3",
)


def client():
    if not os.environ.get("TOGETHER_API_KEY"):
        sys.exit("error: TOGETHER_API_KEY is not set.\n"
                 "       export TOGETHER_API_KEY=... and re-run.")
    from together import Together
    return Together()


def upload(cl, path: Path) -> str:
    """Upload one split. check=True runs Together's validator before we pay."""
    print(f"[upload] {path.relative_to(ROOT)} ...", flush=True)
    resp = cl.files.upload(file=path, purpose="fine-tune", check=True)
    file_id = resp.id
    print(f"[upload] {path.name} -> {file_id}")
    return file_id


def main() -> None:
    ap = argparse.ArgumentParser()
    # Qwen3.5-4B is directly fine-tunable (confirmed via `ft model-limits`), so the
    # bring-your-own-model path is unnecessary; --hf-model stays available in case a
    # future base is not in the catalog.
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-4B",
                    help="model to fine-tune; must appear in `ft model-limits`")
    ap.add_argument("--hf-model", default=None,
                    help="optional HF repo to start from, if not a catalog model")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"),
                    help="only needed if the HF repo is gated")
    ap.add_argument("--train-file-id", help="reuse an already-uploaded training file "
                                            "instead of uploading again")
    ap.add_argument("--valid-file-id", help="reuse an already-uploaded validation file")
    ap.add_argument("--estimate", action="store_true", help="upload and price, do not train")
    ap.add_argument("--launch", action="store_true", help="actually create the job (costs money)")
    ap.add_argument("--list-models", action="store_true", help="list catalog models and exit")
    ap.add_argument("--list-files", action="store_true", help="list uploaded files and exit")
    ap.add_argument("--watch", metavar="JOB_ID", help="poll an existing job to completion")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override PLAN['n_epochs'] for this launch")
    ap.add_argument("--watch-after", action="store_true",
                    help="after --launch, block and poll until the job finishes")
    args = ap.parse_args()

    if args.epochs:
        PLAN['n_epochs'] = args.epochs

    if args.list_files:
        for f in client().files.list():
            print(f"  {getattr(f, 'id', '?')}  {getattr(f, 'filename', '?')}  "
                  f"lines={getattr(f, 'line_count', '?')}  "
                  f"bytes={getattr(f, 'bytes', '?')}  "
                  f"purpose={getattr(f, 'purpose', '?')}")
        return

    if args.list_models:
        cl = client()
        for m in cl.models.list():
            mid = getattr(m, "id", "")
            if "qwen" in mid.lower():
                print(f"  {mid}")
        return

    if args.watch:
        watch(client(), args.watch)
        return

    reuse = bool(args.train_file_id)
    train_f, valid_f = DATA / "train.jsonl", DATA / "valid.jsonl"
    if not reuse:
        for f in (train_f, valid_f):
            if not f.exists():
                sys.exit(f"error: {f} missing. Run scripts/11_to_together.py first.")

    print("=== plan ===")
    print(f"  base model (infra)  {args.base_model}")
    print(f"  fine-tuned model    {args.hf_model}")
    if reuse:
        print(f"  training file       {args.train_file_id} (already uploaded)")
        print(f"  validation file     {args.valid_file_id or '(none)'}")
    else:
        print(f"  training file       {train_f.relative_to(ROOT)} "
              f"({sum(1 for _ in train_f.open())} records)")
        print(f"  validation file     {valid_f.relative_to(ROOT)} "
              f"({sum(1 for _ in valid_f.open())} records)")
    for k, v in PLAN.items():
        print(f"  {k:28s} {v}")

    if not (args.estimate or args.launch):
        print("\nplan only. --estimate to price it, --launch to train.")
        return

    cl = client()
    if reuse:
        train_id, valid_id = args.train_file_id, args.valid_file_id
    else:
        train_id = upload(cl, train_f)
        valid_id = upload(cl, valid_f)

    if args.estimate:
        price = cl.fine_tuning.estimate_price(
            training_file=train_id, validation_file=valid_id,
            model=args.base_model, n_epochs=PLAN["n_epochs"], n_evals=PLAN["n_evals"],
        )
        print(f"\n[estimate] {price}")
        print("re-run with --launch to start.")
        return

    create_kwargs = dict(training_file=train_id)
    if valid_id:
        create_kwargs['validation_file'] = valid_id
    job = cl.fine_tuning.create(
        **create_kwargs,
        model=args.base_model,
        from_hf_model=args.hf_model,
        hf_api_token=args.hf_token,
        **PLAN,
    )
    print(f"\n[launch] job {job.id}")
    print(f"[launch] watch: ./.venv/bin/python scripts/12_train_together.py --watch {job.id}")
    if args.watch_after:
        watch(cl, job.id)


def watch(cl, job_id: str, interval: int = 60) -> None:
    """Poll until the job leaves a running state, printing status transitions."""
    last = None
    while True:
        job = cl.fine_tuning.retrieve(job_id)
        status = str(getattr(job, "status", "?"))
        if status != last:
            print(f"[{time.strftime('%H:%M:%S')}] {status}", flush=True)
            last = status
        if any(s in status.lower() for s in ("completed", "error", "failed", "cancelled")):
            name = getattr(job, "output_name", None) or getattr(job, "model_output_name", None)
            if name:
                print(f"[done] output model: {name}")
            return
        time.sleep(interval)


if __name__ == "__main__":
    main()
