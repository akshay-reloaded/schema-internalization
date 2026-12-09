"""95% bootstrap confidence intervals for the paper's headline numbers.

Every result in this paper is one training run scored on a 180-item sample, so
the honest error bar is over *items*: resample the scored items with
replacement, recompute the metric with the same evaluate.aggregate that built
the tables, and take the 2.5th and 97.5th percentiles. Comparisons made on the
same items (round 4 against round 5 on test_para, say) are resampled *paired*
-- one draw of item indices applied to both -- so the interval is on the
difference itself, not on two overlapping marginals. This captures sampling
noise in the test set, not seed-to-seed training variance, which one seed
cannot measure.

Reads per-item score files only; runs no model.

  python scripts/23_bootstrap_ci.py            # markdown table
  python scripts/23_bootstrap_ci.py --json out # plus machine-readable
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from harnessft.evaluate import ItemScore, aggregate  # noqa: E402

R = ROOT / "results"
B = 10_000
SEED = 20261108


def items(name: str) -> list[ItemScore]:
    return [ItemScore(**json.loads(line)) for line in (R / name).open()]


def point(scores: list[ItemScore], metric: str) -> float | None:
    v = aggregate(scores).get(metric)
    return None if v is None else float(v)


def ci_single(scores, metric, rng):
    n = len(scores)
    vals = []
    for _ in range(B):
        v = point([scores[rng.randrange(n)] for _ in range(n)], metric)
        if v is not None:
            vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def ci_paired(a, b, metric, rng):
    """Difference b - a over items present in both, matched by request text."""
    ka = {s.text: s for s in a}
    pairs = [(ka[s.text], s) for s in b if s.text in ka]
    n = len(pairs)
    if n < 0.9 * min(len(a), len(b)):
        raise SystemExit(f"only {n} shared items: these runs scored different samples")
    diffs = []
    for _ in range(B):
        draw = [pairs[rng.randrange(n)] for _ in range(n)]
        va, vb = point([p[0] for p in draw], metric), point([p[1] for p in draw], metric)
        if va is not None and vb is not None:
            diffs.append(vb - va)
    diffs.sort()
    full = point([p[1] for p in pairs], metric) - point([p[0] for p in pairs], metric)
    return full, diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1], n


SINGLE = [
    # (label, items file, metric)
    ("R4 none test_iid EM", "items_ft_r4_test_iid_none_loop0.jsonl", "exact_match"),
    ("R4 none test_para EM", "items_ft_r4_test_para_none_loop0.jsonl", "exact_match"),
    ("R4 none test_para abstention", "items_ft_r4_test_para_none_loop0.jsonl", "abstention_accuracy"),
    ("R4 none test_multi EM", "items_ft_r4_multi_test_multi_none_loop5.jsonl", "multi_exact_match"),
    ("base full test_multi stopped early", "items_base_multi_test_multi_full_loop5.jsonl", "multi_stopped_early_rate"),
    ("R5 none test_select EM", "items_r5v_c2__test_select_test_select_none_loop0.jsonl", "exact_match"),
    ("R5 none test_select tool selection", "items_r5v_c2__test_select_test_select_none_loop0.jsonl", "tool_selection_accuracy"),
    ("R5 none test_iid_t2 EM", "items_r5v_c2__test_iid_t2_test_iid_t2_none_loop0.jsonl", "exact_match"),
    ("R5 none test_para_t2 EM", "items_r5v_c2__test_para_t2_test_para_t2_none_loop0.jsonl", "exact_match"),
    ("R5 none test_multi_cross EM", "items_r5v_c2__test_multi_cross_test_multi_cross_none_loop5.jsonl", "multi_exact_match"),
]

PAIRED = [
    # (label, items A, items B, metric): reports B - A
    # No test_iid pair against the base: test_iid was regenerated at round 2 and
    # the base run predates it, sharing 5 of 180 items with round 4's sample.
    # test_para (frozen since round 1) and test_multi are the paired comparisons.
    ("R4 none vs base full, test_para EM", "items_base_test_para_full_loop0.jsonl", "items_ft_r4_test_para_none_loop0.jsonl", "exact_match"),
    ("R4 none vs base full, test_multi EM", "items_base_multi_test_multi_full_loop5.jsonl", "items_ft_r4_multi_test_multi_none_loop5.jsonl", "multi_exact_match"),
    ("C1: R5 vs R4 (none), test_iid EM", "items_r5_c1_r4_test_iid_none_loop0.jsonl", "items_r5v_c1__test_iid_test_iid_none_loop0.jsonl", "exact_match"),
    ("C1: R5 vs R4 (none), test_para EM", "items_r5_c1_r4_test_para_none_loop0.jsonl", "items_r5v_c1__test_para_test_para_none_loop0.jsonl", "exact_match"),
    ("C1: R5 vs R4 (none), test_multi EM", "items_r5_c1_r4_multi_test_multi_none_loop5.jsonl", "items_r5v_c1__test_multi_test_multi_none_loop5.jsonl", "multi_exact_match"),
    ("C3: R5 none vs base gold-schema, test_iid EM", "items_r5_base_test_iid_full_one_loop0.jsonl", "items_r5v_c1__test_iid_test_iid_none_loop0.jsonl", "exact_match"),
    ("C3: R5 none vs base gold-schema, test_para EM", "items_r5_base_test_para_full_one_loop0.jsonl", "items_r5v_c1__test_para_test_para_none_loop0.jsonl", "exact_match"),
    ("C3: R5 none vs base gold-schema, test_iid_t2 EM", "items_r5_base_test_iid_t2_full_one_loop0.jsonl", "items_r5v_c2__test_iid_t2_test_iid_t2_none_loop0.jsonl", "exact_match"),
    ("C3: R5 none vs base gold-schema, test_para_t2 EM", "items_r5_base_test_para_t2_full_one_loop0.jsonl", "items_r5v_c2__test_para_t2_test_para_t2_none_loop0.jsonl", "exact_match"),
    ("engine: vLLM bf16 vs MLX 8-bit, test_para EM", "items_r5_c1__test_para_test_para_none_loop0.jsonl", "items_r5v_c1__test_para_test_para_none_loop0.jsonl", "exact_match"),
    ("engine: vLLM bf16 vs MLX 8-bit, test_para_t2 EM", "items_r5_c2__test_para_t2_test_para_t2_none_loop0.jsonl", "items_r5v_c2__test_para_t2_test_para_t2_none_loop0.jsonl", "exact_match"),
    # the 1,160-update control: round-5 corpus at round 4's per-example exposure
    ("control vs R4 (none), test_para EM", "items_r5_c1_r4_test_para_none_loop0.jsonl", "items_r5c_c1__test_para_test_para_none_loop0.jsonl", "exact_match"),
    ("control vs R4 (none), test_multi EM", "items_r5_c1_r4_multi_test_multi_none_loop5.jsonl", "items_r5c_c1__test_multi_test_multi_none_loop5.jsonl", "multi_exact_match"),
    ("control vs R5 (none), test_para EM", "items_r5v_c1__test_para_test_para_none_loop0.jsonl", "items_r5c_c1__test_para_test_para_none_loop0.jsonl", "exact_match"),
    ("control vs R5 (none), test_multi EM", "items_r5v_c1__test_multi_test_multi_none_loop5.jsonl", "items_r5c_c1__test_multi_test_multi_none_loop5.jsonl", "multi_exact_match"),
    ("control vs R5 (none), test_para_t2 EM", "items_r5v_c2__test_para_t2_test_para_t2_none_loop0.jsonl", "items_r5c_c2__test_para_t2_test_para_t2_none_loop0.jsonl", "exact_match"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    rng = random.Random(SEED)
    out = {}
    print(f"95% bootstrap CIs, {B:,} resamples over items, seed {SEED}\n")
    print("| quantity | value | 95% CI | n |\n|---|---|---|---|")
    for label, f, m in SINGLE:
        s = items(f)
        v = point(s, m)
        lo, hi = ci_single(s, m, rng)
        out[label] = {"value": v, "lo": lo, "hi": hi, "n": len(s)}
        print(f"| {label} | {100*v:.1f} | [{100*lo:.1f}, {100*hi:.1f}] | {len(s)} |")
    print("\n| paired difference (B - A) | diff | 95% CI | n pairs |\n|---|---|---|---|")
    for label, fa, fb, m in PAIRED:
        d, lo, hi, n = ci_paired(items(fa), items(fb), m, rng)
        out[label] = {"diff": d, "lo": lo, "hi": hi, "n": n}
        sig = "" if lo <= 0 <= hi else " *"
        print(f"| {label} | {100*d:+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}]{sig} | {n} |")
    print("\n* interval excludes zero")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))
        print(f"[write] {args.json}")


if __name__ == "__main__":
    main()
