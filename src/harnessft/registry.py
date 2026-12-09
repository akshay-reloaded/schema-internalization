"""Name -> implementation lookup for the tools under study.

Rounds 1-4 had one tool, so `datagen`, `harness` and `evaluate` could import its
`TOOL_NAME`, `validate_args` and `execute` directly. Round 5 adds a second, and
every one of those call sites now has to ask *which* tool a call is for.

This module is the single place that knows the answer. It deliberately exposes
the same four names each tool module already provides, so the dispatch is a
dictionary lookup rather than a class hierarchy:

    spec = SPECS[call["name"]]
    result = spec.execute(call["arguments"])

`PARAMS_BY_TOOL` supports the interference metric described in
docs/two_tool_plan.md 3: a parameter that belongs only to the *other* tool's
schema appearing in a call is evidence the two interfaces have bled together in
weight space, and nothing else produces it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from . import tool as _t1
from . import tool2 as _t2


@dataclass(frozen=True)
class ToolSpec:
    name: str
    schema: dict[str, Any]
    rules: str
    validate_args: Callable[[dict[str, Any]], Any]
    canonicalize: Callable[[dict[str, Any]], dict[str, Any]]
    execute: Callable[[dict[str, Any]], dict[str, Any]]


READ_TOOL = _t1.TOOL_NAME       # stratos_fleet_query
WRITE_TOOL = _t2.TOOL_NAME      # stratos_workorder_create

SPECS: dict[str, ToolSpec] = {
    _t1.TOOL_NAME: ToolSpec(
        name=_t1.TOOL_NAME,
        schema=_t1.TOOL_SCHEMA,
        rules=_t1.TOOL_RULES,
        validate_args=_t1.validate_args,
        canonicalize=_t1.canonicalize,
        execute=_t1.execute,
    ),
    _t2.TOOL_NAME: ToolSpec(
        name=_t2.TOOL_NAME,
        schema=_t2.TOOL_SCHEMA,
        rules=_t2.TOOL_RULES,
        validate_args=_t2.validate_args,
        canonicalize=_t2.canonicalize,
        execute=_t2.execute,
    ),
}

TOOL_NAMES = list(SPECS)

# Parameter names each tool accepts, and the ones unique to each. `fleet_id` and
# `region` are shared on purpose (see tool2's module docstring), so they are
# excluded from the leakage sets -- their presence is never by itself evidence
# of confusion.
PARAMS_BY_TOOL: dict[str, set[str]] = {
    name: set(spec.schema["function"]["parameters"]["properties"])
    for name, spec in SPECS.items()
}
SHARED_PARAMS: set[str] = set.intersection(*PARAMS_BY_TOOL.values())
EXCLUSIVE_PARAMS: dict[str, set[str]] = {
    name: params - SHARED_PARAMS for name, params in PARAMS_BY_TOOL.items()
}


def get(name: str) -> ToolSpec:
    """Look up a tool by the name a model emitted, raising a useful error."""
    try:
        return SPECS[name]
    except KeyError:
        raise KeyError(f"unknown tool {name!r}; known: {TOOL_NAMES}") from None


def foreign_params(tool_name: str, args: dict[str, Any]) -> set[str]:
    """Parameters in `args` that belong exclusively to a *different* tool.

    Returns an empty set for an unknown tool name -- a hallucinated tool is a
    selection failure, already counted as such, and not additionally a leak.
    """
    if tool_name not in SPECS:
        return set()
    others: set[str] = set()
    for other, params in EXCLUSIVE_PARAMS.items():
        if other != tool_name:
            others |= params
    return set(args) & others
