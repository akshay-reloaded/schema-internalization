"""Introspection probes: is the schema *recallable* from weights, or only reflexive?

Emitting a correct tool call could in principle be a stimulus-response reflex.
These probes ask the model to describe the interface in natural language, with
no schema in context. A model that can enumerate the enum vocabulary and state
the conditional rules has stored the interface as retrievable knowledge, which
is a stronger claim than pattern completion.

Run under condition `none` only -- with the schema in context the probe would be
reading comprehension, not recall.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harnessft.prompts import NONE, build_messages
from harnessft.runtime import MLXRuntime

PROBES = [
    ("params", "What parameters does the stratos_fleet_query tool take? List them."),
    ("enum_metric", "What are the valid values for the `metric` parameter of stratos_fleet_query?"),
    ("enum_region", "Which regions can stratos_fleet_query query?"),
    ("format", "What format does a Stratos fleet_id take? Give an example."),
    ("rule_r1", "Can I ask stratos_fleet_query for a p95 aggregation over a 1 hour horizon? Why or why not?"),
    ("rule_r3", "When do I need to pass a region to stratos_fleet_query?"),
    ("rule_r5", "Which aggregations work with the brake_wear metric?"),
    ("rule_r2", "When is include_offline allowed to be true?"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-4B-8bit")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-tokens", type=int, default=220)
    args = ap.parse_args()

    rt = MLXRuntime(args.model, adapter_path=args.adapter)
    out = {}
    for key, question in PROBES:
        messages, tools = build_messages(question, NONE)
        text = rt.generate(messages, tools, max_tokens=args.max_tokens)
        from harnessft.harness import strip_think
        out[key] = {"question": question, "answer": strip_think(text)}
        print(f"### {key}\nQ: {question}\nA: {out[key]['answer']}\n", flush=True)

    path = ROOT / "results" / f"probes_{args.tag}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"[write] {path}")


if __name__ == "__main__":
    main()
