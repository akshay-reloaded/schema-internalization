"""Round-5 tables, recomputed from per-item score files.

Reads results/items_<tag>_<split>_<condition>_loop<k>.jsonl and re-aggregates
with evaluate.aggregate, so every number in section 6.12 comes from one code path
whatever machine produced the items: the round-4 control and the base baselines
were scored on the Mac (MLX/Metal), the round-5 adapter on the GX10 (MLX/CUDA).
Re-aggregating rather than reading summary files also covers runs that were
stopped before their summary was written.

  python scripts/19_report_r5.py            # markdown tables to stdout
  python scripts/19_report_r5.py --json out # plus every metric, machine-readable
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from harnessft.evaluate import ItemScore, aggregate  # noqa: E402

RESULTS = ROOT / "results"
SPLITS = ("test_multi_cross", "test_multi_t2", "test_iid_t2", "test_para_t2",
          "test_select", "test_multi", "test_iid", "test_para")
# Split names are listed rather than pattern-matched: a GX10 tag carries the split
# twice ("r5v_c1__test_iid_test_iid_none_loop0"), and a lazy wildcard cuts it at
# the first occurrence, silently dropping every round-5 file.
NAME = re.compile(r"items_(?P<tag>.+)_(?P<split>" + "|".join(SPLITS) + r")_(?P<cond>none|full_one|full)_loop(?P<loop>\d+)\.jsonl$")

# column label -> (tag prefixes, condition). A tag is "<prefix>" on the Mac runs
# and "<prefix>__<split>" on the GX10 runs; the prefix is what identifies it.
SOURCES = {
    "base, both schemas": (("r5_base", "r5_base_multi"), "full"),
    "base, gold schema only": (("r5_base", "r5_base_multi"), "full_one"),
    "round 4, no schema": (("r5_c1_r4", "r5_c1_r4_multi"), "none"),
    "round 5, no schema": (("r5v_c1", "r5v_c2"), "none"),
    "round 5, both schemas": (("r5v_ft_full",), "full"),
    # the control: round-5 corpus at round 4's per-example exposure (8 epochs)
    "round 5, 1,160 updates": (("r5c_c1", "r5c_c2"), "none"),
    "round 5, 1,160 updates, both schemas": (("r5c_ft_full",), "full"),
    # the same round-5 adapter on the MLX/8-bit path, where it finished: the
    # cross-engine check for the vLLM/bf16 numbers above, not a result column
    "round 5, no schema (MLX 8-bit)": (("r5_c1", "r5_c2"), "none"),
}


def load(path: Path) -> list[ItemScore]:
    return [ItemScore(**json.loads(line)) for line in path.open()]


def collect() -> dict[tuple[str, str], dict]:
    """{(column label, split): aggregate} for every items file found."""
    out: dict[tuple[str, str], dict] = {}
    for p in sorted(RESULTS.glob("items_*.jsonl")):
        m = NAME.match(p.name)
        if not m:
            continue
        prefix = m["tag"].split("__")[0]
        for label, (prefixes, cond) in SOURCES.items():
            if prefix in prefixes and m["cond"] == cond:
                out[(label, m["split"])] = aggregate(load(p))
    return out


def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}"


def table(res: dict, splits: list[str], rows: list[tuple[str, str, callable]]) -> str:
    labels = [l for l in SOURCES if any((l, s) in res for s in splits)]
    lines = []
    for split in splits:
        present = [l for l in labels if (l, split) in res]
        if not present:
            continue
        lines.append(f"\n**{split}**\n")
        lines.append("| | " + " | ".join(present) + " |")
        lines.append("|---|" + "---|" * len(present))
        for name, key, fmt in rows:
            lines.append(f"| {name} | " + " | ".join(fmt(res[(l, split)].get(key)) for l in present) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    res = collect()
    tok = lambda x: "—" if x is None else f"{x:,.0f}"
    single = [("exact match", "exact_match", pct), ("abstention", "abstention_accuracy", pct),
              ("clarification", "clarify_accuracy", pct), ("balanced", "balanced_task_score", pct),
              ("over-trigger", "over_trigger_rate", pct), ("rule violations", "rule_violation_rate", pct),
              ("tool selection", "tool_selection_accuracy", pct),
              ("param leakage", "param_leakage_rate", pct),
              ("region-rule errors", "region_rule_error_rate", pct),
              ("cross-tool rule errors", "crosstool_rule_error_rate", pct),
              ("prompt tokens", "mean_prompt_tokens", tok), ("n", "n", tok)]
    multi = [("multi-call exact match", "multi_exact_match", pct), ("call recall", "multi_call_recall", pct),
             ("stopped early", "multi_stopped_early_rate", pct),
             ("tool selection", "tool_selection_accuracy", pct),
             ("param leakage", "param_leakage_rate", pct),
             ("cross-tool rule errors", "crosstool_rule_error_rate", pct),
             ("prompt tokens / turn", "mean_prompt_tokens", tok), ("n", "n", tok)]
    print("## Single-call splits")
    print(table(res, ["test_iid", "test_para", "test_iid_t2", "test_para_t2", "test_select"], single))
    print("\n## Multi-call splits")
    print(table(res, ["test_multi", "test_multi_t2", "test_multi_cross"], multi))
    if args.json:
        args.json.write_text(json.dumps({f"{l}|{s}": v for (l, s), v in res.items()}, indent=1))
        print(f"\n[write] {args.json}")


if __name__ == "__main__":
    main()
