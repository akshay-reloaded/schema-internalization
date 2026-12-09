"""Assemble result tables from the summary JSON files in results/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

ROWS = [
    ("call_rate", "Call rate", "competence"),
    ("call_validity", "Call validity (schema+rules)", "competence"),
    ("exact_match", "Exact argument match", "competence"),
    ("exact_match_positive", "  ...on positive items", "competence"),
    ("exact_match_repair", "  ...on repair items", "competence"),
    ("arg_field_accuracy", "Per-field argument accuracy", "competence"),
    ("rule_violation_rate", "Rule violation rate", "competence"),
    ("abstention_accuracy", "Abstention accuracy", "restraint"),
    ("over_trigger_rate", "Over-trigger rate", "restraint"),
    ("over_trigger_nearmiss", "  ...on near-miss negatives", "restraint"),
    ("over_trigger_general", "  ...on general negatives", "restraint"),
    ("clarify_accuracy", "Clarification accuracy (R3)", "restraint"),
    ("balanced_task_score", "Balanced task score", "headline"),
    ("mean_prompt_tokens", "Mean prompt tokens", "cost"),
]


def load_all() -> dict[str, dict]:
    merged: dict[str, dict] = {}
    for path in sorted(RESULTS.glob("summary_*.json")):
        merged.update(json.loads(path.read_text()))
    return merged


def fmt(value) -> str:
    if value is None:
        return "--"
    if isinstance(value, float) and value <= 1.0:
        return f"{value * 100:.1f}"
    return f"{value:,.0f}" if isinstance(value, (int, float)) else str(value)


def table(summary: dict[str, dict], split: str) -> str:
    keys = [k for k in summary if k.split("|")[1] == split]
    if not keys:
        return f"_No results for {split}._\n"
    keys.sort(key=lambda k: (k.split("|")[0] != "base", k))
    header = [f"{k.split('|')[0]} / {k.split('|')[2]}" for k in keys]
    lines = ["| Metric | " + " | ".join(header) + " |",
             "|---|" + "---|" * len(keys)]
    for metric, label, _ in ROWS:
        cells = [fmt(summary[k].get(metric)) for k in keys]
        if all(c == "--" for c in cells):
            continue
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append(f"| n | " + " | ".join(str(summary[k]["n"]) for k in keys) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    summary = load_all()
    if not summary:
        print("no summaries found in results/", file=sys.stderr)
        raise SystemExit(1)
    splits = sorted({k.split("|")[1] for k in summary})
    out = []
    for split in splits:
        out.append(f"### {split}\n")
        out.append(table(summary, split))
    text = "\n".join(out)
    print(text)
    (RESULTS / "tables.md").write_text(text)


if __name__ == "__main__":
    main()
