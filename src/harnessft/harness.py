"""A minimal agentic runtime.

The loop is deliberately small and identical across every experimental
condition: render prompt -> generate -> parse tool call -> execute -> feed the
result back -> generate final answer. Nothing in the loop depends on whether the
tool schema came from the prompt or from the weights, which is the point: the
same harness serves both, so any measured difference is attributable to where
the schema lives.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .prompts import build_messages
from .registry import SPECS, get as get_tool
from .tool import DEFAULTS, TOOL_NAME, TOOL_SCHEMA

# Parameter types across *every* registered tool. XML tool-call syntax carries
# no types, so coercion is schema-driven -- and with two tools the schema a name
# belongs to is not known until the call is parsed. Merging is safe only while
# shared names agree on type, which the assertion below enforces rather than
# assumes: `fleet_id` and `region` are string in both, and a future tool that
# reused one of those names with a different type would fail loudly here rather
# than silently mis-cast at eval time.
_PROPS: dict[str, Any] = {}
for _spec in SPECS.values():
    for _name, _p in _spec.schema["function"]["parameters"]["properties"].items():
        _prev = _PROPS.get(_name)
        if _prev is not None and _prev.get("type") != _p.get("type"):
            raise RuntimeError(
                f"parameter {_name!r} has conflicting types across tools: "
                f"{_prev.get('type')} vs {_p.get('type')}")
        _PROPS[_name] = _p

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
FUNCTION_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
# A completion may begin mid-think when the prompt already opened the block,
# leaving a dangling close tag with no opener.
DANGLING_THINK_RE = re.compile(r"^.*?</think>", re.DOTALL)


def _drop_reasoning(text: str) -> str:
    body = THINK_RE.sub("", text)
    if "</think>" in body:
        body = DANGLING_THINK_RE.sub("", body, count=1)
    return body


def _coerce(name: str, raw: str) -> Any:
    """Cast an XML parameter string to the JSON type the schema declares.

    Values arrive from the template as text. Coercion is schema-driven rather
    than guessed, and an uncoercible value is left as the raw string so the
    validator reports a type error instead of the parser hiding it.
    """
    spec = _PROPS.get(name)
    raw = raw.strip()
    if spec is None:
        return raw
    kind = spec.get("type")
    if kind == "integer":
        try:
            return int(raw)
        except ValueError:
            return raw
    if kind == "boolean":
        low = raw.lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        return raw
    if kind == "number":
        try:
            return float(raw)
        except ValueError:
            return raw
    return raw


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract tool calls from a model completion, ignoring any <think> block.

    Two payload dialects appear inside `<tool_call>`, and which one a model emits
    is a property of its chat template rather than of the model's competence:

      Qwen3.5      <function=name><parameter=k>v</parameter></function>
      Qwen3        {"name": ..., "arguments": {...}}

    XML is tried first so the path that produced every number in section 6 is
    bit-for-bit unchanged; JSON is a fallback for models whose template renders
    that way. A parser that knew only one dialect would score the other model at
    zero while it was in fact emitting perfectly good calls -- silently, because
    an unparsed block is indistinguishable from no call at all.
    """
    body = _drop_reasoning(text)
    calls: list[dict[str, Any]] = []
    for block in TOOL_CALL_RE.findall(body):
        match = FUNCTION_RE.search(block)
        if match:
            fn_name, params_blob = match.group(1), match.group(2)
            # XML parameter values arrive as strings, so cast them to the types
            # the schema declares.
            args = {name: _coerce(name, value) for name, value in PARAM_RE.findall(params_blob)}
            calls.append({"name": fn_name, "arguments": args})
            continue
        try:
            payload = json.loads(block)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(payload, dict) or "name" not in payload:
            continue
        args = payload.get("arguments", {})
        if isinstance(args, str):
            # Some servers stringify the arguments object.
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        if not isinstance(args, dict):
            continue
        # JSON values are already typed; no coercion needed or wanted.
        calls.append({"name": payload["name"], "arguments": args})
    return calls


def strip_think(text: str) -> str:
    return _drop_reasoning(text).strip()


@dataclass
class TraceStep:
    role: str
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RunResult:
    user_text: str
    condition: str
    called_tool: bool
    tool_calls: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    final_text: str
    prompt_tokens_first: int
    prompt_tokens_total: int
    completion_tokens_total: int
    trace: list[TraceStep] = field(default_factory=list)
    error: str | None = None


class Harness:
    """Runs one user request to completion under a given prompt condition."""

    def __init__(
        self,
        generate: Callable[[list[dict], list[dict] | None, int], str],
        count_prompt_tokens: Callable[[list[dict], list[dict] | None], int],
        count_tokens: Callable[[str], int],
        max_tool_calls: int = 1,
    ) -> None:
        self.generate = generate
        self.count_prompt_tokens = count_prompt_tokens
        self.count_tokens = count_tokens
        self.max_tool_calls = max_tool_calls

    def run(self, user_text: str, condition: str, max_tokens: int = 384,
            tools_available: "list[str] | None" = None,
            gold_tool: str | None = None) -> RunResult:
        messages, tools = build_messages(user_text, condition,
                                         tools=tools_available, gold_tool=gold_tool)
        prompt_tokens_first = self.count_prompt_tokens(messages, tools)
        prompt_tokens_total = prompt_tokens_first
        completion_tokens_total = 0

        trace: list[TraceStep] = [TraceStep(m["role"], m["content"]) for m in messages]
        all_calls: list[dict[str, Any]] = []
        all_results: list[dict[str, Any]] = []
        final_text = ""
        error: str | None = None

        for _ in range(self.max_tool_calls + 1):
            completion = self.generate(messages, tools, max_tokens)
            completion_tokens_total += self.count_tokens(completion)
            calls = parse_tool_calls(completion)

            if not calls:
                final_text = strip_think(completion)
                trace.append(TraceStep("assistant", final_text))
                break

            call = calls[0]
            all_calls.append(call)
            trace.append(TraceStep("assistant", strip_think(completion), tool_calls=[call]))

            # Dispatch on the name the model emitted. A hallucinated tool is an
            # error the model sees and can recover from, exactly as a schema
            # violation is -- not a crash.
            if call["name"] not in SPECS:
                result = {"status": "error", "errors": [f"no such tool: {call['name']}"]}
            else:
                result = get_tool(call["name"]).execute(call["arguments"])
            all_results.append(result)

            messages = messages + [
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": call}]},
                {"role": "tool", "content": json.dumps(result)},
            ]
            prompt_tokens_total += self.count_prompt_tokens(messages, tools)
            trace.append(TraceStep("tool", json.dumps(result)))
        else:
            error = "max_tool_calls exceeded"

        return RunResult(
            user_text=user_text,
            condition=condition,
            called_tool=bool(all_calls),
            tool_calls=all_calls,
            tool_results=all_results,
            final_text=final_text,
            prompt_tokens_first=prompt_tokens_first,
            prompt_tokens_total=prompt_tokens_total,
            completion_tokens_total=completion_tokens_total,
            trace=trace,
            error=error,
        )
