"""Convert the corpus to the OpenAI-compatible dialect Together's validator expects.

The local MLX run trains straight off data/*.jsonl because Qwen's chat template is
lenient about three things a strict validator is not:

  tool_calls[].id      absent here; required, and it is what a tool result refers
                       back to. Generated deterministically per record so a
                       re-run produces a byte-identical file.
  tool.tool_call_id    absent here; must name the call the result answers.
  function.arguments   a dict here; the spec says a JSON-encoded *string*.

Assistant content is additionally set to null (not "") on tool-call turns, which
is what the spec models and what some validators require.

Writes to data/together/ and never touches the originals -- the local MLX path
keeps reading data/*.jsonl unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["train", "valid"]


def convert_record(rec: dict, rec_idx: int) -> dict:
    """Rewrite one record's messages in place-safe fashion, returning a new dict."""
    out = []
    pending_id: str | None = None
    call_n = 0

    for msg in rec["messages"]:
        m = dict(msg)

        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                # Deterministic: same input record always yields the same ids.
                cid = f"call_{rec_idx}_{call_n}"
                call_n += 1
                fn = tc["function"]
                args = fn["arguments"]
                calls.append({
                    "id": cid,
                    "type": tc.get("type", "function"),
                    "function": {
                        "name": fn["name"],
                        # dict -> JSON string. sort_keys so the rendered target text
                        # is stable across runs rather than dict-order dependent.
                        "arguments": (args if isinstance(args, str)
                                      else json.dumps(args, sort_keys=True)),
                    },
                })
            m["tool_calls"] = calls
            # The spec models a tool-call turn as having no textual content.
            m["content"] = None
            # Only the last call can be answered by the next tool message; this
            # corpus emits exactly one call per assistant turn.
            pending_id = calls[-1]["id"]

        elif m.get("role") == "tool":
            if pending_id is None:
                raise ValueError(f"record {rec_idx}: tool message with no preceding call")
            m["tool_call_id"] = pending_id
            pending_id = None

        out.append(m)

    return {"messages": out}


def main() -> None:
    dest_dir = ROOT / "data" / "together"
    dest_dir.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        src = ROOT / "data" / f"{split}.jsonl"
        dst = dest_dir / f"{split}.jsonl"
        n_calls = n_results = 0

        with src.open() as fh, dst.open("w") as out:
            for i, line in enumerate(fh):
                rec = convert_record(json.loads(line), i)
                for m in rec["messages"]:
                    n_calls += len(m.get("tool_calls") or [])
                    n_results += m.get("role") == "tool"
                out.write(json.dumps(rec) + "\n")

        print(f"[write] {dst.relative_to(ROOT)}  "
              f"records={i + 1}  tool_calls={n_calls}  tool_results={n_results}")


if __name__ == "__main__":
    main()
