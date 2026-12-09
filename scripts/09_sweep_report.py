"""Read the checkpoint sweep and say whether over-training caused the memorization.

Overfitting of the kind this experiment cares about does not show up in
validation loss -- that went flat at ~1,600 and stayed flat (Figure 1). It shows
up as a *divergence between the two test splits*: the model keeps getting better
on wording it has seen while getting worse on wording it has not.

So the diagnostic is the gap, not either number alone:

    memorization gap = exact match on test_iid - exact match on test_para

A gap that widens with training length is the signature. If test_para peaks at
some checkpoint and declines after it, that checkpoint is where training should
have stopped, and the headline result in section 6 is pessimistic.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FINAL_ITERS = 4428


def load() -> dict[int, dict[str, dict]]:
    """{iteration: {split: metrics}} for every `none`-condition run present."""
    runs: dict[int, dict[str, dict]] = {}
    for path in sorted(RESULTS.glob("summary_*.json")):
        tag = path.stem[len("summary_"):]
        if tag == "ft":
            iters = FINAL_ITERS
        elif (m := re.fullmatch(r"ft(\d{4})", tag)):
            iters = int(m.group(1))
        else:
            continue
        for key, metrics in json.loads(path.read_text()).items():
            _, split, condition, _ = key.split("|")
            if condition == "none":
                runs.setdefault(iters, {})[split] = metrics
    return runs


def main() -> None:
    runs = load()
    complete = {i: v for i, v in runs.items() if {"test_iid", "test_para"} <= v.keys()}
    if not complete:
        raise SystemExit("no complete checkpoint evaluations found -- run "
                         "scripts/08_checkpoint_sweep.sh first")

    rows = []
    for it in sorted(complete):
        iid = complete[it]["test_iid"]["exact_match"] * 100
        para = complete[it]["test_para"]["exact_match"] * 100
        rows.append((it, iid, para, iid - para,
                     complete[it]["test_para"]["balanced_task_score"] * 100,
                     complete[it]["test_para"]["abstention_accuracy"] * 100))

    print(f"{'iters':>6} {'iid EM':>8} {'para EM':>8} {'gap':>7} "
          f"{'para bal':>9} {'abstain':>9}")
    print("-" * 52)
    best = max(rows, key=lambda r: r[2])
    for it, iid, para, gap, bal, abst in rows:
        mark = "  <- best test_para" if it == best[0] else ""
        print(f"{it:>6} {iid:>8.1f} {para:>8.1f} {gap:>7.1f} "
              f"{bal:>9.1f} {abst:>9.1f}{mark}")

    # Restraint may be learned later than competence. If so, an early stop that
    # improves test_para could still cost the H2 result, and the exact-match
    # columns alone would not show it.
    weak = [(it, a) for it, _, _, _, _, a in rows if a < 95]
    if weak:
        print("\n!! abstention below 95% at iteration(s): " +
              ", ".join(f"{it} ({a:.1f}%)" for it, a in weak) +
              "\n   The final adapter holds 100%. An earlier checkpoint that scores\n"
              "   better on test_para but worse here is not a better model -- it is\n"
              "   trading restraint for competence. Read the balanced column, not EM.")

    final = next((r for r in rows if r[0] == FINAL_ITERS), None)
    print()
    if final is None:
        print("The final checkpoint has not been evaluated as tag 'ft'; "
              "the comparison below needs it.")
        return
    if best[0] == FINAL_ITERS:
        print(f"test_para never peaks early -- the best checkpoint is the last one "
              f"({final[2]:.1f}). Training length is NOT the cause of the "
              f"paraphrase gap; it is corpus phrasing variety, as section 7 assumes.")
    else:
        delta = best[2] - final[2]
        print(f"test_para peaks at iteration {best[0]} ({best[2]:.1f}) and ends at "
              f"{final[2]:.1f} -- a loss of {delta:.1f} points from training past "
              f"the peak.")
        print(f"Over the same stretch the memorization gap moves from "
              f"{best[3]:.1f} to {final[3]:.1f} points.")
        if delta >= 2:
            print(f"\nThat is the over-training signature: continued training bought "
                  f"in-distribution accuracy at the cost of generalization. "
                  f"Iteration {best[0]} is where this recipe should stop.")
        else:
            print("\nThe decline is under 2 points -- suggestive, but within the "
                  "noise of a single run at this sample size. Treat it as weak "
                  "evidence and repeat with a second seed before claiming it.")

    out = RESULTS / "sweep.json"
    out.write_text(json.dumps(
        {str(it): {"iid_em": iid, "para_em": para, "gap": gap,
                   "para_balanced": bal, "para_abstention": abst}
         for it, iid, para, gap, bal, abst in rows}, indent=2))
    print(f"\n[write] {out}")


if __name__ == "__main__":
    main()
