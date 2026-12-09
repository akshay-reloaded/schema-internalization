"""Metrics for the schema-internalization experiment.

Scoring is deliberately split into two families, because a tool baked into
weights can fail in two opposite directions and a single accuracy number would
hide one of them:

  Competence  -- when the tool IS needed, is the call emitted, valid, and
                 argument-for-argument correct (including the conditional
                 rules)?
  Restraint   -- when the tool is NOT needed, is it correctly withheld?
                 Internalising a tool makes it always "available", so
                 over-triggering is the characteristic failure mode and is
                 measured explicitly.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from .tool import DEFAULTS, TOOL_NAME, canonicalize, validate_args

TOOL_KINDS = {"positive", "repair", "multi", "crosstool_read",
              "crosstool_write", "multi_crosstool"}
MULTI_KINDS = {"multi", "multi_crosstool"}
ABSTAIN_KINDS = {"negative_general", "negative_nearmiss", "clarify"}

ARG_FIELDS = ["fleet_id", "metric", "horizon", "agg", "scope", "region", "include_offline",
              "limit", "unit_system"]

# Per-field accuracy has to be scored against the fields the *called* tool
# actually has. Scoring a work order against tool 1's field list would count
# seven absent-in-both fields as hits and inflate the number.
from .registry import EXCLUSIVE_PARAMS, READ_TOOL, SPECS, WRITE_TOOL, foreign_params

ARG_FIELDS_BY_TOOL: dict[str, list[str]] = {
    name: sorted(spec.schema["function"]["parameters"]["properties"])
    for name, spec in SPECS.items()
}


def _fields_for(tool_name: str | None) -> list[str]:
    return ARG_FIELDS_BY_TOOL.get(tool_name or READ_TOOL, ARG_FIELDS)


def _validate_for(tool_name: str, args: dict[str, Any]):
    return SPECS[tool_name].validate_args(args)


def _canon_for(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    return SPECS[tool_name].canonicalize(args)


@dataclass
class ItemScore:
    kind: str
    text: str
    called_tool: bool
    should_call: bool
    # competence
    call_valid: bool | None = None
    exact_match: bool | None = None
    field_hits: int = 0
    field_total: int = 0
    rule_violations: list[str] = field(default_factory=list)
    # restraint
    correct_abstention: bool | None = None
    # cost
    prompt_tokens: int = 0
    completion_tokens: int = 0
    predicted_args: dict[str, Any] | None = None
    gold_args: dict[str, Any] | None = None
    # multi-call only
    n_calls_expected: int = 0
    n_calls_made: int = 0
    calls_recall: float | None = None      # share of required calls that were made
    calls_precision: float | None = None   # share of made calls that were required
    # two-tool only (round 5)
    gold_tool: str | None = None
    predicted_tool: str | None = None
    tool_correct: bool | None = None       # did the first call name the right tool
    foreign_param_count: int = 0           # params belonging only to the other tool
    foreign_params: list[str] = field(default_factory=list)


def _effective(args: dict[str, Any]) -> dict[str, Any]:
    """Canonical form with defaults materialised, for per-field comparison."""
    out = dict(DEFAULTS)
    out.update(canonicalize(args))
    return out


def _call_key(args: dict[str, Any]) -> tuple:
    """A hashable identity for a call, in canonical form.

    Canonicalizing first means a call that states an optional argument at its
    default is the same call as one that omits it, exactly as in the single-call
    path.
    """
    return tuple(sorted(canonicalize(args or {}).items(), key=lambda kv: kv[0]))


def score_multi(kind: str, text: str, gold_calls: list[dict[str, Any]],
                predicted_calls: list[dict[str, Any]],
                prompt_tokens: int, completion_tokens: int,
                gold_tools: list[str] | None = None) -> ItemScore:
    """Score a request that needs several calls.

    The comparison is between *sets*, not sequences: asking for fuel before
    coolant is no more correct than the reverse, so ordering carries no
    information and scoring it would punish a correct answer for an arbitrary
    choice. Duplicates are collapsed for the same reason -- issuing the same call
    twice adds nothing, and should not count twice toward recall.

    `exact_match` stays all-or-nothing, consistent with the single-call metric:
    every required call made, and no call that was not required. Recall and
    precision are reported alongside it to separate the two ways of failing --
    stopping early (the round 1 and 2 failure, section 7) from over-calling.
    """
    score = ItemScore(kind=kind, text=text, called_tool=bool(predicted_calls),
                      should_call=True, prompt_tokens=prompt_tokens,
                      completion_tokens=completion_tokens,
                      gold_args=gold_calls[0] if gold_calls else None)

    tools = gold_tools or [READ_TOOL] * len(gold_calls)
    score.gold_tool = tools[0] if tools else None
    # A cross-tool trace is only correct if each call is the right call *on the
    # right tool*, so the key carries the tool name.
    wanted = {(t, _call_key(c)) for t, c in zip(tools, gold_calls)}
    got, violations, all_valid = set(), [], True
    leaked_all: list[str] = []
    for call in predicted_calls:
        name = call.get("name")
        if name not in SPECS:
            all_valid = False
            violations.append(f"wrong tool name: {name!r}")
            continue
        args = call.get("arguments", {})
        leaked_all.extend(foreign_params(name, args))
        verdict = _validate_for(name, args)
        all_valid = all_valid and verdict.ok
        violations.extend(e for e in verdict.errors
                          if e[:1] in ("R", "W") and e[1:2].isdigit())
        got.add((name, _call_key(args)))

    score.n_calls_expected = len(wanted)
    score.n_calls_made = len(got)
    score.calls_recall = round(len(wanted & got) / len(wanted), 4) if wanted else None
    score.calls_precision = round(len(wanted & got) / len(got), 4) if got else 0.0
    score.call_valid = all_valid and bool(predicted_calls)
    score.exact_match = wanted == got
    score.rule_violations = violations
    score.predicted_args = predicted_calls[0].get("arguments") if predicted_calls else None
    score.predicted_tool = predicted_calls[0].get("name") if predicted_calls else None
    score.tool_correct = (score.predicted_tool == score.gold_tool) if predicted_calls else False
    score.foreign_params = sorted(set(leaked_all))
    score.foreign_param_count = len(leaked_all)

    # Field-level credit over the calls that were matched positionally against
    # their nearest gold counterpart, so a near-miss on one call of four is not
    # scored the same as making no calls at all.
    score.field_total = sum(len(_fields_for(t)) for t in tools)
    remaining = [dict(c) for c in gold_calls]
    for call in predicted_calls:
        pred = _effective(call.get("arguments", {}) or {})
        if not remaining:
            break
        best = max(remaining, key=lambda g: sum(1 for k in ARG_FIELDS
                                                if _effective(g).get(k) == pred.get(k)))
        score.field_hits += sum(1 for k in ARG_FIELDS if _effective(best).get(k) == pred.get(k))
        remaining.remove(best)
    return score


def score_item(kind: str, text: str, gold_args: dict[str, Any] | None,
               predicted_calls: list[dict[str, Any]],
               prompt_tokens: int, completion_tokens: int,
               gold_calls: list[dict[str, Any]] | None = None,
               gold_tool: str | None = None,
               gold_tools: list[str] | None = None) -> ItemScore:
    if kind in MULTI_KINDS and gold_calls:
        return score_multi(kind, text, gold_calls, predicted_calls,
                           prompt_tokens, completion_tokens,
                           gold_tools=gold_tools or ([gold_tool] * len(gold_calls)
                                                     if gold_tool else None))
    gold_tool = gold_tool or READ_TOOL
    should_call = kind in TOOL_KINDS
    called = bool(predicted_calls)
    score = ItemScore(
        kind=kind, text=text, called_tool=called, should_call=should_call,
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
        gold_args=gold_args, gold_tool=gold_tool if should_call else None,
    )

    if not should_call:
        score.correct_abstention = not called
        if called:
            score.predicted_args = predicted_calls[0].get("arguments")
        return score

    if not called:
        score.call_valid = False
        score.exact_match = False
        score.field_total = len(_fields_for(gold_tool))
        score.tool_correct = False
        return score

    call = predicted_calls[0]
    pred_args = call.get("arguments", {})
    score.predicted_args = pred_args

    predicted_tool = call.get("name")
    score.predicted_tool = predicted_tool
    score.tool_correct = predicted_tool == gold_tool
    # Parameters belonging only to the other tool: the cleanest evidence that two
    # internalised interfaces have bled together (docs/two_tool_plan.md 3).
    leaked = sorted(foreign_params(predicted_tool, pred_args)) if predicted_tool else []
    score.foreign_params = leaked
    score.foreign_param_count = len(leaked)

    if predicted_tool not in SPECS:
        score.call_valid = False
        score.exact_match = False
        score.rule_violations = [f"wrong tool name: {predicted_tool!r}"]
        score.field_total = len(_fields_for(gold_tool))
        return score

    verdict = _validate_for(predicted_tool, pred_args)
    score.call_valid = verdict.ok
    # Rule ids are R1-R5 for the read tool and W1-W5 for the write tool.
    score.rule_violations = [e for e in verdict.errors if e[:1] in ("R", "W") and e[1:2].isdigit()]

    if predicted_tool != gold_tool:
        # Called the wrong tool: the call cannot match, and per-field comparison
        # against a different schema is meaningless.
        score.exact_match = False
        score.field_total = len(_fields_for(gold_tool))
        return score

    fields_ = _fields_for(gold_tool)
    pred_eff = _effective(pred_args) if gold_tool == READ_TOOL else dict(pred_args)
    gold_eff = _effective(gold_args or {}) if gold_tool == READ_TOOL else dict(gold_args or {})
    score.field_hits = sum(1 for k in fields_ if pred_eff.get(k) == gold_eff.get(k))
    score.field_total = len(fields_)
    score.exact_match = (_canon_for(gold_tool, pred_args)
                         == _canon_for(gold_tool, gold_args or {}))
    return score


def _region_required(tool_name: str, args: dict[str, Any]) -> bool:
    """Whether `tool_name`'s own region rule demands `region` for these arguments.

    R3 (read): region iff scope == "depot". W3 (write): region iff
    notify == "depot_lead". Each tool's defaults fill an absent trigger, so the
    rule is evaluated exactly as that tool's validator would evaluate it.
    """
    from . import tool, tool2
    if tool_name == READ_TOOL:
        return args.get("scope", tool.DEFAULTS["scope"]) == "depot"
    return args.get("notify", tool2.DEFAULTS["notify"]) == "depot_lead"


def crosstool_region_error(tool_name: str | None, args: dict[str, Any] | None) -> bool | None:
    """True when a call gets `region` wrong by its own tool's rule but right by
    the other tool's -- right rule shape, wrong trigger.

    This is the specific bleed section 2 of the plan designs for: R3 and W3 gate
    the same parameter on different conditions, so a model that has merged the
    two interfaces includes or drops `region` on the other tool's trigger. The
    other tool's trigger is evaluated on the same call's arguments with that
    tool's defaults, which keeps the test mechanical: no judgement about what
    the request "meant". None when the call names no known tool.
    """
    if tool_name not in (READ_TOOL, WRITE_TOOL) or args is None:
        return None
    other = WRITE_TOOL if tool_name == READ_TOOL else READ_TOOL
    has_region = "region" in args
    own_ok = has_region == _region_required(tool_name, args)
    other_ok = has_region == _region_required(other, args)
    return (not own_ok) and other_ok


def _two_tool_metrics(scores: list[ItemScore]) -> dict[str, Any]:
    """Selection and interference metrics. Empty when only one tool appears.

    `param_leakage_rate` is the interference signal: a call carrying a parameter
    that belongs exclusively to the *other* tool's schema. `fleet_id` and
    `region` are shared by both tools and are excluded, so a leak cannot be
    produced by anything except the two interfaces mixing in weight space.
    """
    called = [s for s in scores if s.should_call and s.predicted_tool is not None]
    if not called:
        return {}
    gold_tools = {s.gold_tool for s in scores if s.gold_tool}
    out: dict[str, Any] = {
        "tool_selection_accuracy": round(
            sum(1 for s in called if s.tool_correct) / len(called), 4),
        "param_leakage_rate": round(
            sum(1 for s in called if s.foreign_param_count) / len(called), 4),
        "n_scored_calls": len(called),
    }
    # Of calls that get `region` wrong by their own tool's rule, how many are
    # explained by the other tool's trigger. Reported with its denominator so a
    # rate over a handful of errors is not read as a strong signal.
    region_wrong = [s for s in called
                    if s.predicted_tool in (READ_TOOL, WRITE_TOOL)
                    and ("region" in (s.predicted_args or {}))
                    != _region_required(s.predicted_tool, s.predicted_args or {})]
    cross = [s for s in called if crosstool_region_error(s.predicted_tool, s.predicted_args)]
    out["region_rule_error_rate"] = round(len(region_wrong) / len(called), 4)
    out["crosstool_rule_error_rate"] = round(len(cross) / len(called), 4)
    out["n_region_errors"] = len(region_wrong)
    out["n_crosstool_region_errors"] = len(cross)
    # Per-gold-tool breakdown, so a drop can be attributed to one interface
    # rather than averaged across both.
    for tool in sorted(gold_tools):
        subset = [s for s in called if s.gold_tool == tool]
        if not subset:
            continue
        short = tool.split("_")[-1]
        out[f"selection_{short}"] = round(
            sum(1 for s in subset if s.tool_correct) / len(subset), 4)
        ems = [s.exact_match for s in subset if s.exact_match is not None]
        if ems:
            out[f"exact_match_{short}"] = round(sum(ems) / len(ems), 4)
    leaks: dict[str, int] = {}
    for s in called:
        for pname in s.foreign_params:
            leaks[pname] = leaks.get(pname, 0) + 1
    if leaks:
        out["leaked_params"] = dict(sorted(leaks.items(), key=lambda kv: -kv[1]))
    return out


def aggregate(scores: list[ItemScore]) -> dict[str, Any]:
    tool_items = [s for s in scores if s.should_call]
    abstain_items = [s for s in scores if not s.should_call]
    nearmiss = [s for s in scores if s.kind == "negative_nearmiss"]
    general = [s for s in scores if s.kind == "negative_general"]
    clarify = [s for s in scores if s.kind == "clarify"]
    repair = [s for s in scores if s.kind == "repair"]
    positive = [s for s in scores if s.kind == "positive"]

    def frac(items: list[ItemScore], pred) -> float | None:
        if not items:
            return None
        return round(sum(1 for i in items if pred(i)) / len(items), 4)

    field_hits = sum(s.field_hits for s in tool_items)
    field_total = sum(s.field_total for s in tool_items)

    out: dict[str, Any] = {
        "n": len(scores),
        "n_tool": len(tool_items),
        "n_abstain": len(abstain_items),
        # competence
        "call_rate": frac(tool_items, lambda s: s.called_tool),
        "call_validity": frac(tool_items, lambda s: s.call_valid is True),
        "exact_match": frac(tool_items, lambda s: s.exact_match is True),
        "arg_field_accuracy": round(field_hits / field_total, 4) if field_total else None,
        "exact_match_positive": frac(positive, lambda s: s.exact_match is True),
        "exact_match_repair": frac(repair, lambda s: s.exact_match is True),
        "rule_violation_rate": frac(tool_items, lambda s: bool(s.rule_violations)),
        # restraint
        "abstention_accuracy": frac(abstain_items, lambda s: s.correct_abstention is True),
        "over_trigger_rate": frac(abstain_items, lambda s: s.called_tool),
        "over_trigger_nearmiss": frac(nearmiss, lambda s: s.called_tool),
        "over_trigger_general": frac(general, lambda s: s.called_tool),
        "clarify_accuracy": frac(clarify, lambda s: s.correct_abstention is True),
        # cost
        "mean_prompt_tokens": round(sum(s.prompt_tokens for s in scores) / len(scores), 1) if scores else None,
        "mean_completion_tokens": round(sum(s.completion_tokens for s in scores) / len(scores), 1) if scores else None,
    }

    # A single headline number that penalises both failure directions.
    comp = out["exact_match"]
    rest = out["abstention_accuracy"]
    if comp is not None and rest is not None:
        n_t, n_a = len(tool_items), len(abstain_items)
        out["balanced_task_score"] = round((comp * n_t + rest * n_a) / (n_t + n_a), 4)
    else:
        out["balanced_task_score"] = None

    multi = [s for s in scores if s.kind in MULTI_KINDS]
    if multi:
        out["n_multi"] = len(multi)
        out["multi_exact_match"] = frac(multi, lambda s: s.exact_match is True)
        out["multi_call_recall"] = round(
            sum(s.calls_recall or 0 for s in multi) / len(multi), 4)
        out["multi_call_precision"] = round(
            sum(s.calls_precision or 0 for s in multi) / len(multi), 4)
        # The round 1/2 failure mode: stopping before every required call is made.
        out["multi_stopped_early_rate"] = frac(
            multi, lambda s: s.n_calls_made < s.n_calls_expected)
        out["multi_mean_calls_expected"] = round(
            sum(s.n_calls_expected for s in multi) / len(multi), 2)
        out["multi_mean_calls_made"] = round(
            sum(s.n_calls_made for s in multi) / len(multi), 2)
        by_arity: dict[int, list[ItemScore]] = defaultdict(list)
        for s in multi:
            by_arity[s.n_calls_expected].append(s)
        out["multi_exact_match_by_arity"] = {
            n: frac(v, lambda s: s.exact_match is True) for n, v in sorted(by_arity.items())}

    by_rule: dict[str, int] = defaultdict(int)
    for s in tool_items:
        for violation in s.rule_violations:
            by_rule[violation.split(":")[0]] += 1
    out["rule_violations_by_rule"] = dict(sorted(by_rule.items()))
    out.update(_two_tool_metrics(scores))

    return out


def dump_scores(scores: list[ItemScore], path) -> None:
    with open(path, "w") as fh:
        for s in scores:
            fh.write(json.dumps(asdict(s)) + "\n")
