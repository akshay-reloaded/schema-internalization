"""Measure the prompt-token cost of the tool interface, decomposed by source.

Training-free: this quantifies exactly what schema internalization is buying,
independent of whether the fine-tune succeeds. Run over the real evaluation
splits rather than one hand-picked request, so the numbers are distributional.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer

from harnessft.prompts import FULL, NONE, SCHEMA_ONLY, build_messages
from harnessft.tool import TOOL_RULES, TOOL_SCHEMA

MODEL = "Qwen/Qwen3.5-4B"


def count(tok, messages, tools) -> int:
    # return_dict=False is required: transformers 5.x otherwise returns a
    # BatchEncoding, and len() would silently count its keys rather than tokens.
    return len(tok.apply_chat_template(
        messages, tools=tools, add_generation_prompt=True,
        enable_thinking=False, tokenize=True, return_dict=False,
    ))


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL)

    rows = []
    for split in ("test_iid", "test_para"):
        rows += [json.loads(l) for l in (ROOT / "data" / f"{split}.jsonl").open()]

    per_condition: dict[str, list[int]] = {}
    for condition in (FULL, SCHEMA_ONLY, NONE):
        counts = []
        for row in rows:
            messages, tools = build_messages(row["text"], condition)
            counts.append(count(tok, messages, tools))
        per_condition[condition] = counts

    schema_json_tokens = len(tok.encode(json.dumps(TOOL_SCHEMA)))
    rules_tokens = len(tok.encode(TOOL_RULES))

    mean = {c: statistics.mean(v) for c, v in per_condition.items()}
    fixed_overhead = mean[FULL] - mean[NONE]
    rules_cost = mean[FULL] - mean[SCHEMA_ONLY]
    schema_block_cost = mean[SCHEMA_ONLY] - mean[NONE]
    boilerplate = schema_block_cost - schema_json_tokens

    out = {
        "n_requests": len(rows),
        "mean_prompt_tokens": {c: round(v, 1) for c, v in mean.items()},
        "median_prompt_tokens": {c: statistics.median(v) for c, v in per_condition.items()},
        "max_prompt_tokens": {c: max(v) for c, v in per_condition.items()},
        "decomposition": {
            "tool_schema_json": schema_json_tokens,
            "chat_template_tool_boilerplate": round(boilerplate, 1),
            "conditional_rules_prose": round(rules_cost, 1),
            "total_removable_overhead": round(fixed_overhead, 1),
        },
        "reduction_vs_full_pct": round(100 * fixed_overhead / mean[FULL], 2),
        "payload_share_under_full_pct": round(100 * mean[NONE] / mean[FULL], 2),
        # The rules alone are what a JSON schema cannot express, and they are
        # roughly a fifth of the removable overhead.
        "rules_share_of_overhead_pct": round(100 * rules_cost / fixed_overhead, 2),
    }

    # Projection: production agents carry many tools. Only the schema and its
    # rules scale with tool count -- the chat template's tool-format boilerplate
    # is emitted once regardless of how many tools follow it, and the generic
    # system prompt and user turn are not tool costs at all.
    per_tool = schema_json_tokens + rules_cost
    out["per_tool_marginal_tokens"] = round(per_tool, 1)
    out["projected_overhead_tokens_by_tool_count"] = {
        str(n): round(boilerplate + per_tool * n) for n in (1, 5, 10, 20, 50)
    }

    # Multi-turn amplification: our harness re-renders the tool block on every
    # step of the agentic loop, so a single tool-calling task pays it twice.
    out["multi_turn_note"] = (
        "One tool round-trip re-renders the tool block, so a completed "
        f"single-call task pays ~{round(2 * fixed_overhead)} overhead tokens under `full`."
    )

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "token_accounting.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
