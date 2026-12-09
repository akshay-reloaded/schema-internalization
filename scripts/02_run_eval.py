"""Run the harness over evaluation splits under one or more prompt conditions.

Loads the model once and sweeps conditions, because model load dominates
wall-clock. Writes per-item scores and an aggregate summary to results/.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harnessft import memcap
from harnessft.evaluate import aggregate, dump_scores, score_item
from harnessft.harness import Harness
from harnessft.prompts import CONDITIONS
from harnessft.registry import READ_TOOL, TOOL_NAMES
from harnessft.runtime import MLXRuntime


def load_split(name: str, limit: int | None, seed: int = 7) -> list[dict]:
    rows = [json.loads(line) for line in (ROOT / "data" / f"{name}.jsonl").open()]
    if limit is not None and limit < len(rows):
        # Stratify by kind so a subsample keeps every behaviour class represented.
        by_kind: dict[str, list[dict]] = {}
        for row in rows:
            by_kind.setdefault(row["kind"], []).append(row)
        rng = random.Random(seed)
        out: list[dict] = []
        for kind, items in sorted(by_kind.items()):
            rng.shuffle(items)
            share = max(1, round(limit * len(items) / len(rows)))
            out.extend(items[:share])
        rng.shuffle(out)
        return out[:limit]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-4B-8bit")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", required=True, help="label for output files, e.g. 'base' or 'ft'")
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--tools", nargs="+", default=None, choices=TOOL_NAMES,
                    help="which tool schemas the prompted conditions inject. Defaults "
                         "to all registered tools. Pass just the read tool to reproduce "
                         "the rounds 1-4 `full` condition, which was one tool and 1,105 "
                         "prompt tokens rather than two and 1,787.")
    ap.add_argument("--splits", nargs="+", default=["test_iid", "test_para"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--max-tool-calls", type=int, default=1,
                    help="0 = score the first turn only (tool-call correctness and "
                         "abstention); 1 = run the full agentic loop to a final answer")
    ap.add_argument("--backend", choices=["mlx", "fireworks", "vllm"], default="mlx",
                    help="mlx runs the model locally; fireworks calls a deployed "
                         "adapter over the API (--model is then the served model id); "
                         "vllm calls a local OpenAI-compatible server named by "
                         "HARNESSFT_API_URL, rendering prompts with HARNESSFT_TOKENIZER")
    ap.add_argument("--workers", type=int, default=1,
                    help="concurrent in-flight requests. Leave at 1 for mlx (one "
                         "local GPU, so concurrency only adds contention). Raise it "
                         "for fireworks, where wall-clock is what you are billed for.")
    args = ap.parse_args()

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    t0 = time.time()
    if args.backend == "vllm" and not os.environ.get("HARNESSFT_API_URL"):
        raise SystemExit("--backend vllm needs HARNESSFT_API_URL, e.g. "
                         "http://127.0.0.1:8000/v1/completions")
    if args.backend in ("fireworks", "vllm"):
        from harnessft.fireworks_runtime import FireworksRuntime
        rt = FireworksRuntime(args.model, adapter_path=args.adapter)
    else:
        memcap.apply()
        rt = MLXRuntime(args.model, adapter_path=args.adapter)
    print(f"[load] {rt.name} in {time.time() - t0:.0f}s", flush=True)

    harness = Harness(rt.generate, rt.count_prompt_tokens, rt.count_tokens,
                      max_tool_calls=args.max_tool_calls)

    summary: dict[str, dict] = {}
    for split in args.splits:
        rows = load_split(split, args.limit)
        for condition in args.conditions:
            t1 = time.time()

            def run_one(row: dict) -> dict:
                # Which tool this item is for. Absent on the tool-1 splits built
                # before round 5, which is why it defaults rather than raising.
                gold_tool = row.get("tool") or READ_TOOL
                # full_one is a perfect retriever. For a cross-tool trace the
                # right retrieval is every tool the trace uses, so it injects
                # them all; injecting only `gold_tool` -- which these rows lack,
                # and so defaults to the read tool -- would give the oracle a
                # task it cannot complete and flatter whatever it is compared to.
                cond, tools_avail = condition, args.tools
                needed = sorted(set(row.get("gold_tools") or []))
                if condition == "full_one" and len(needed) > 1:
                    cond, tools_avail = "full", needed
                run = harness.run(row["text"], cond, max_tokens=args.max_tokens,
                                  tools_available=tools_avail, gold_tool=gold_tool)
                return score_item(
                    kind=row["kind"], text=row["text"], gold_args=row["gold_args"],
                    predicted_calls=run.tool_calls,
                    prompt_tokens=run.prompt_tokens_first,
                    completion_tokens=run.completion_tokens_total,
                    gold_tool=gold_tool, gold_tools=row.get("gold_tools"),
                    # Present only on compound items; absent elsewhere, so the
                    # single-call splits score exactly as they did before.
                    gold_calls=row.get("gold_calls"),
                )

            if args.workers > 1:
                # Scores are collected by index, not by completion order, so the
                # per-item output file stays byte-comparable with a serial run.
                scores = [None] * len(rows)
                done = 0
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futures = {pool.submit(run_one, row): i for i, row in enumerate(rows)}
                    for fut in as_completed(futures):
                        scores[futures[fut]] = fut.result()
                        done += 1
                        if done % 25 == 0:
                            rate = done / (time.time() - t1)
                            print(f"    {split}/{condition} {done}/{len(rows)} "
                                  f"({rate:.2f} it/s, {args.workers} workers)", flush=True)
            else:
                scores = []
                for i, row in enumerate(rows, 1):
                    scores.append(run_one(row))
                    if i % 25 == 0:
                        rate = i / (time.time() - t1)
                        print(f"    {split}/{condition} {i}/{len(rows)} ({rate:.2f} it/s)", flush=True)
            key = f"{args.tag}|{split}|{condition}|loop{args.max_tool_calls}"
            agg = aggregate(scores)
            agg["elapsed_s"] = round(time.time() - t1, 1)
            agg["tools_injected"] = list(args.tools) if args.tools else list(TOOL_NAMES)
            summary[key] = agg
            dump_scores(scores, results_dir / f"items_{args.tag}_{split}_{condition}_loop{args.max_tool_calls}.jsonl")
            line = (f"[done] {key}  EM={agg['exact_match']} abstain={agg['abstention_accuracy']} "
                    f"balanced={agg['balanced_task_score']} ptok={agg['mean_prompt_tokens']}")
            if agg.get("n_multi"):
                line += (f" | multi EM={agg['multi_exact_match']} "
                         f"recall={agg['multi_call_recall']} "
                         f"stopped_early={agg['multi_stopped_early_rate']} "
                         f"calls={agg['multi_mean_calls_made']}/{agg['multi_mean_calls_expected']}")
            print(line + f" ({agg['elapsed_s']}s)", flush=True)

    out_path = results_dir / f"summary_{args.tag}.json"
    existing = json.loads(out_path.read_text()) if out_path.exists() else {}
    existing.update(summary)
    out_path.write_text(json.dumps(existing, indent=2))
    print(f"[write] {out_path}")
    memcap.report_peak(f"eval:{args.tag}")


if __name__ == "__main__":
    main()
