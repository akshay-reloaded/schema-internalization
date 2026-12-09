"""Measure how much of each test split's *wording* the model saw during training.

The corpus partitions its phrase banks into a train half and a held-out half
(§4.2), so `test_iid` is meant to reuse training phrasings on new requests while
`test_para` is meant to avoid them. That is a claim about the generator, and this
script checks it against the emitted data.

Two measures, neither of which needs a model:

  verbatim overlap   test requests appearing word-for-word in training. Must be
                     zero, or the evaluation is contaminated and every accuracy
                     number is meaningless.
  4-gram overlap     share of each request's four-word sequences that occur
                     anywhere in training. This is the graded measure: it
                     separates "new question, familiar words" from "new question,
                     new words", which is exactly the axis the two test splits
                     are designed to isolate.

Reported alongside accuracy, this is what distinguishes fit from generalization.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NGRAM = 4


def user_texts(path: Path) -> list[str]:
    out: list[str] = []
    for line in path.open():
        row = json.loads(line)
        if "messages" in row:
            out.extend(m["content"].strip().lower()
                       for m in row["messages"] if m.get("role") == "user")
        elif "text" in row:
            out.append(row["text"].strip().lower())
    return out


def ngrams(text: str, n: int = NGRAM) -> set[str]:
    words = text.split()
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def main() -> None:
    train = user_texts(ROOT / "data" / "train.jsonl")
    train_verbatim = set(train)
    train_ngrams: set[str] = set()
    for text in train:
        train_ngrams |= ngrams(text)

    report: dict[str, object] = {
        "ngram_n": NGRAM,
        "train_requests": len(train),
        "train_unique_requests": len(train_verbatim),
        "train_unique_ngrams": len(train_ngrams),
        "splits": {},
    }

    for split in ("test_iid", "test_para"):
        texts = user_texts(ROOT / "data" / f"{split}.jsonl")
        shares = []
        for text in texts:
            grams = ngrams(text)
            if grams:
                shares.append(len(grams & train_ngrams) / len(grams))
        report["splits"][split] = {
            "n": len(texts),
            "verbatim_in_train": sum(1 for t in texts if t in train_verbatim),
            "mean_ngram_overlap_pct": round(statistics.mean(shares) * 100, 1),
            "median_ngram_overlap_pct": round(statistics.median(shares) * 100, 1),
        }

    out = ROOT / "results" / "split_overlap.json"
    out.write_text(json.dumps(report, indent=2))

    print(f"train: {report['train_unique_requests']:,} unique requests, "
          f"{report['train_unique_ngrams']:,} unique {NGRAM}-grams\n")
    for split, s in report["splits"].items():
        print(f"{split:10} n={s['n']:4}  verbatim in train: {s['verbatim_in_train']}  "
              f"{NGRAM}-gram overlap: mean {s['mean_ngram_overlap_pct']}% "
              f"median {s['median_ngram_overlap_pct']}%")
    print(f"\n[write] {out}")


if __name__ == "__main__":
    main()
