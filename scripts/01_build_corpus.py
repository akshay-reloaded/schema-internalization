"""Build the training corpus and the evaluation splits.

Splits and what each one isolates:

  train       in-distribution surface forms and depot codes.
  valid       same distribution as train; used only for the loss curve.
  test_iid    unseen samples, seen surface forms. Measures fit.
  test_para   held-out surface forms AND held-out depot codes. Measures whether
              the model internalised the tool or memorised training strings.

Every split is deduplicated against train, so a test item is never a string the
model was trained on.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harnessft.datagen import (build_multi_split, build_split, to_eval_record,
                               to_training_records)
from harnessft.datagen2 import (build_crosstool_multi_split, build_multi_t2_split,
                                build_select_split, build_t2_split)
from harnessft.prompts import GENERIC_SYSTEM
from harnessft.registry import READ_TOOL, WRITE_TOOL

DATA = Path(__file__).resolve().parents[1] / "data"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def main() -> None:
    DATA.mkdir(exist_ok=True)

    train = build_split(n_query=2000, n_negative=560, split="train", seed=11,
                        repair_fraction=0.35, n_clarify=450)
    valid = build_split(n_query=200, n_negative=40, split="train", seed=22,
                        repair_fraction=0.35, n_clarify=20)
    test_iid = build_split(n_query=300, n_negative=70, split="train", seed=33,
                           repair_fraction=0.35, n_clarify=35, neg_split="test")
    # A second validation set, drawn from the HELD-OUT phrase banks rather than
    # the training ones. `valid` measures in-distribution fit and nothing else --
    # in round 1 it reached 0.003 while test_para exact match was 53.5, so its
    # loss carried no information about the thing the paper is about. Loss on
    # held-out phrasings does track generalization, which makes this the split to
    # hand a training service that reports an eval metric for you.
    #
    # Seeded apart from test_para and deduplicated against it, so test_para stays
    # a clean held-out set even if this one is used for model selection.
    # Compound requests, added in round 3. Roughly a fifth of the training
    # examples, which is deliberate: rounds 1 and 2 installed a strong "one call
    # then answer" habit over 1,954 traces, so a sprinkle of counter-examples
    # would not shift it. test_multi is drawn from the held-out banks, and the
    # single-call splits are left exactly as they were so every earlier number
    # stays comparable.
    multi_train = build_multi_split(500, split="train", seed=66)
    test_multi = build_multi_split(180, split="heldout", seed=77)

    valid_para = build_split(n_query=200, n_negative=40, split="heldout", seed=55,
                             repair_fraction=0.35, n_clarify=25, neg_split="heldout")
    test_para = build_split(n_query=300, n_negative=50, split="heldout", seed=44,
                            repair_fraction=0.35, n_clarify=35)

    # ---------------- round 5: tool 2 and the selection boundary -------------
    # Sized so that per-tool material stays at round-3 density rather than
    # halving tool 1 to hold the total flat: a drop in tool-1 accuracy has to be
    # attributable to interference, not to tool 1 having been thinned out.
    t2_train = build_t2_split(n_query=1800, n_negative=540, split="train", seed=111,
                              repair_fraction=0.35, n_clarify=500)
    t2_valid = build_t2_split(n_query=180, n_negative=35, split="train", seed=222,
                              repair_fraction=0.35, n_clarify=20)
    test_iid_t2 = build_t2_split(n_query=280, n_negative=65, split="train", seed=333,
                                 repair_fraction=0.35, n_clarify=35, neg_split="test")
    test_para_t2 = build_t2_split(n_query=280, n_negative=45, split="heldout", seed=444,
                                  repair_fraction=0.35, n_clarify=35)

    select_train = build_select_split(700, split="train", seed=555)
    test_select = build_select_split(200, split="heldout", seed=666)

    # Multi-turn for tool 2, and across the two tools. Rounds 1-4 taught
    # sequencing for tool 1 only, so without these the model would carry a
    # "second call means another telemetry read" habit into a two-tool world.
    multi_t2_train = build_multi_t2_split(350, split="train", seed=777)
    test_multi_t2 = build_multi_t2_split(150, split="heldout", seed=888)
    crossmulti_train = build_crosstool_multi_split(350, split="train", seed=999)
    test_multi_cross = build_crosstool_multi_split(150, split="heldout", seed=1010)

    train.extend(multi_train)
    train.extend(t2_train)
    train.extend(select_train)
    train.extend(multi_t2_train)
    train.extend(crossmulti_train)
    valid.extend(t2_valid)
    train_texts = {ex.text for ex in train}
    for name, split in (("valid", valid), ("valid_para", valid_para),
                        ("test_iid", test_iid), ("test_para", test_para),
                        ("test_multi", test_multi),
                        ("test_iid_t2", test_iid_t2), ("test_para_t2", test_para_t2),
                        ("test_select", test_select),
                        ("test_multi_t2", test_multi_t2),
                        ("test_multi_cross", test_multi_cross)):
        before = len(split)
        split[:] = [ex for ex in split if ex.text not in train_texts]
        if before != len(split):
            print(f"  {name}: dropped {before - len(split)} items overlapping train")

    # Training corpus: chat records, two per tool-calling trace.
    records: list[dict] = []
    for ex in train:
        records.extend(to_training_records(ex, GENERIC_SYSTEM))
    valid_records: list[dict] = []
    for ex in valid:
        valid_records.extend(to_training_records(ex, GENERIC_SYSTEM))

    write_jsonl(DATA / "test_multi.jsonl", [to_eval_record(ex) for ex in test_multi])
    import collections as _c
    _ar = _c.Counter(len(ex.gold_calls) for ex in test_multi)
    print(f"test_multi  {len(test_multi):5d}   compound requests, calls each: "
          f"{dict(sorted(_ar.items()))}")

    write_jsonl(DATA / "train.jsonl", records)
    write_jsonl(DATA / "valid.jsonl", valid_records)

    # Drop anything that also appears in test_para: selecting on this split must
    # not leak into the split the results are reported on.
    para_texts = {ex.text for ex in test_para}
    before = len(valid_para)
    valid_para = [ex for ex in valid_para if ex.text not in para_texts]
    if before != len(valid_para):
        print(f"  valid_para: dropped {before - len(valid_para)} items overlapping test_para")
    valid_para_records: list[dict] = []
    for ex in valid_para:
        valid_para_records.extend(to_training_records(ex, GENERIC_SYSTEM))
    write_jsonl(DATA / "valid_para.jsonl", valid_para_records)
    print(f"valid_para     {len(valid_para):5d} -> {len(valid_para_records):5d} supervised records")
    write_jsonl(DATA / "test_iid.jsonl", [to_eval_record(e) for e in test_iid])
    write_jsonl(DATA / "test_para.jsonl", [to_eval_record(e) for e in test_para])

    write_jsonl(DATA / "test_iid_t2.jsonl", [to_eval_record(e) for e in test_iid_t2])
    write_jsonl(DATA / "test_para_t2.jsonl", [to_eval_record(e) for e in test_para_t2])
    write_jsonl(DATA / "test_select.jsonl", [to_eval_record(e) for e in test_select])
    write_jsonl(DATA / "test_multi_t2.jsonl", [to_eval_record(e) for e in test_multi_t2])
    write_jsonl(DATA / "test_multi_cross.jsonl", [to_eval_record(e) for e in test_multi_cross])

    print(f"train examples {len(train):5d} -> {len(records):5d} supervised records")
    print(f"valid examples {len(valid):5d} -> {len(valid_records):5d} supervised records")
    print(f"test_iid  {len(test_iid):5d}   {Counter(e.kind for e in test_iid)}")
    print(f"test_para {len(test_para):5d}   {Counter(e.kind for e in test_para)}")
    print(f"train kind mix {Counter(e.kind for e in train)}")
    print(f"train tool mix {Counter(e.tool for e in train)}")
    print(f"test_iid_t2  {len(test_iid_t2):5d}   {Counter(e.kind for e in test_iid_t2)}")
    print(f"test_para_t2 {len(test_para_t2):5d}   {Counter(e.kind for e in test_para_t2)}")
    print(f"test_select  {len(test_select):5d}   {Counter(e.kind for e in test_select)}"
          f"  gold tools {Counter(e.tool for e in test_select)}")
    print(f"test_multi_t2    {len(test_multi_t2):5d}   calls each "
          f"{dict(sorted(Counter(len(e.gold_calls) for e in test_multi_t2).items()))}")
    print(f"test_multi_cross {len(test_multi_cross):5d}   read-then-write traces")

    # ---- the assertion round 3 needed and did not have -----------------------
    # Round 3 added multi-call traces and pushed restraint records from 12.5% of
    # the corpus to 8.5% purely by growing everything else. Restraint then
    # collapsed to call_rate 1.000 (paper section 6.10) and cost a full retrain
    # to recover. A restraint record is one whose supervised target is a refusal
    # or a clarification -- it never touches a tool.
    restraint = sum(1 for r in records
                    if not any(m.get("tool_calls") or m["role"] == "tool"
                               for m in r["messages"]))
    share = restraint / len(records)
    print(f"restraint records {restraint} / {len(records)} = {share:.1%}")
    if share < 0.125:
        raise SystemExit(
            f"ABORT: restraint share {share:.1%} is below the 12.5% floor.\n"
            f"       That is the round-1 level at which restraint was reliably\n"
            f"       learned; round 3 shipped at 8.5% and lost it entirely.\n"
            f"       Raise n_clarify / n_negative rather than lowering this bound."
        )


if __name__ == "__main__":
    main()
