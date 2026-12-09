"""Corpus synthesis for tool 2, `stratos_workorder_create`, and for the
read/write selection boundary between the two tools.

Structure mirrors `datagen.py` exactly -- same `(train_half, heldout_half)`
phrase banks, same `Example`, same repair-or-clarify policy -- so the two tools
are generated under identical conditions and any difference in their results is
attributable to the tools rather than to how their data was made.

Two things are deliberate.

**Bank density matches tool 1.** Ten training phrasings and two or three
held-out per enum value. Section 6.4 found that giving each value only two or
three training phrasings cost 43 points on held-out wording, and section 6.9
recovered 16 of them by widening the banks alone. Generating tool 2 at round-1
density would reproduce round 1's failure and confound it with interference,
which is the one thing round 5 exists to measure.

**The held-out halves are held out for a reason.** They supply `test_para_t2`
and the held-out half of `test_select`. Do not balance them against the train
halves; the lopsidedness is the experiment.
"""

from __future__ import annotations

import random
from typing import Any

from .datagen import (DEPOT_CODES, Example, REGION_PHRASES, _fleet_id, _half,
                      _pick_phrase)
from .tool2 import (ACTIONS, DEFAULTS, NOTIFY, PRIORITIES, REPLACEMENT_ACTIONS,
                    TOOL_NAME, WINDOWS, canonicalize, execute)

# ---------------------------------------------------------------------------
# Phrase banks: (train half, held-out half)
# ---------------------------------------------------------------------------

ACTION_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    "inspect": (
        ["an inspection", "a diagnostic check", "an inspection booked", "a check-over",
         "a diagnostic inspection", "an inspection scheduled", "a once-over",
         "a diagnostic pass", "an inspection visit", "a workshop inspection"],
        ["a survey of the vehicle", "a condition check"]),
    "replace_pads": (
        ["the brake pads replaced", "a brake pad replacement", "new brake pads fitted",
         "the pads swapped out", "a pad replacement", "the brake pads changed",
         "new pads put on", "the brake pads renewed", "a brake pad swap",
         "the worn pads replaced"],
        ["the friction pads exchanged", "a brake-pad refit"]),
    "replace_tyres": (
        ["the tyres replaced", "a tyre replacement", "new tyres fitted",
         "the tyres swapped out", "a tyre change", "the tyres changed",
         "new rubber fitted", "the tyres renewed", "a tyre swap",
         "the worn tyres replaced"],
        ["the wheels re-shod", "a tyre refit"]),
    "battery_service": (
        ["a battery service", "the battery serviced", "battery servicing",
         "a battery overhaul", "the battery pack serviced", "a battery check and service",
         "the traction battery serviced", "battery maintenance",
         "a service on the battery", "the battery pack maintained"],
        ["a cell-pack service", "the battery attended to"]),
    "oil_change": (
        ["an oil change", "the oil changed", "an oil service",
         "fresh oil put in", "the engine oil changed", "an oil and filter change",
         "the oil replaced", "a routine oil change", "the lubricant changed",
         "an engine oil service"],
        ["a lube service", "the engine oil renewed"]),
    "recalibrate": (
        ["a recalibration", "the sensors recalibrated", "a calibration",
         "the sensors calibrated", "a sensor recalibration", "recalibration booked",
         "a calibration pass", "the instrumentation recalibrated",
         "a scheduled calibration", "the sensor suite recalibrated"],
        ["a bench calibration", "the telemetry re-zeroed"]),
}

PRIORITY_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    "routine": (
        ["as routine", "on the routine schedule", "as a routine job", "at normal priority",
         "as standard work", "in the normal queue", "as a scheduled job",
         "at routine priority", "as ordinary maintenance", "on the standard schedule"],
        ["as a non-urgent job", "at the usual priority"]),
    "urgent": (
        ["as urgent", "at urgent priority", "as a priority job", "urgently",
         "as high priority", "moved up the queue", "as an expedited job",
         "with urgency", "at elevated priority", "as a rush job"],
        ["as a pressing job", "at raised priority"]),
    "emergency": (
        ["as an emergency", "at emergency priority", "as an emergency callout",
         "on emergency dispatch", "as a breakdown emergency", "at the highest priority",
         "as an emergency job", "on the emergency queue", "as a critical emergency",
         "with emergency dispatch"],
        ["as a critical callout", "at emergency grade"]),
}

WINDOW_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    "24h": (
        ["within 24 hours", "inside a day", "within the next 24 hours", "in the next day",
         "before tomorrow is out", "within one day", "inside 24 hours",
         "in the coming 24 hours", "within a 24-hour window", "no later than a day out"],
        ["before the day is out", "inside the next twenty-four hours"]),
    "72h": (
        ["within 72 hours", "inside three days", "within the next 72 hours",
         "in the next three days", "before three days are up", "within three days",
         "inside 72 hours", "in the coming 72 hours", "within a 72-hour window",
         "no later than three days out"],
        ["before the third day", "inside the next seventy-two hours"]),
    "7d": (
        ["within a week", "inside seven days", "within the next week",
         "in the next seven days", "before the week is out", "within seven days",
         "inside a week", "in the coming week", "within a seven-day window",
         "no later than a week out"],
        ["before next week", "inside the coming seven days"]),
    "30d": (
        ["within a month", "inside thirty days", "within the next month",
         "in the next 30 days", "before the month is out", "within thirty days",
         "inside a month", "in the coming month", "within a 30-day window",
         "no later than a month out"],
        ["before month end", "inside the next thirty days"]),
}

NOTIFY_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    "owner": (
        ["and tell the owner", "notifying the owner", "and let the owner know",
         "with the owner notified", "and copy the owner", "informing the owner",
         "and alert the owner", "with notification to the owner",
         "and notify the vehicle owner", "letting the owner know"],
        ["and inform the registered owner", "with the owner told"]),
    "depot_lead": (
        ["and tell the depot lead", "notifying the depot lead", "and let the depot lead know",
         "with the depot lead notified", "and copy the depot lead", "informing the depot lead",
         "and alert the depot lead", "with notification to the depot lead",
         "and notify the depot supervisor", "letting the depot lead know"],
        ["and inform the depot manager", "with the depot lead told"]),
    "none": (
        ["with no notification", "and notify nobody", "without notifying anyone",
         "with notifications off", "and skip the notification", "no alerts please",
         "without alerting anyone", "with nobody notified",
         "and don't notify anyone", "suppressing notifications"],
        ["with alerts suppressed", "and tell no one"]),
}

PARTS_HOLD_PHRASES: tuple[list[str], list[str]] = (
    ["reserving the parts", "and hold the parts", "with parts reserved",
     "and put the parts on hold", "reserving stock for it", "with the parts held",
     "and reserve the components", "holding the parts against it"],
    ["with stock set aside", "and earmark the parts"],
)

COST_CAP_PHRASES: tuple[list[str], list[str]] = (
    ["capped at {n}", "with a spend cap of {n}", "up to {n}", "with a {n} ceiling",
     "not exceeding {n}", "with authorisation up to {n}"],
    ["limited to {n}", "with a budget of {n}"],
)

WO_FRAMES: tuple[list[str], list[str]] = (
    ["Book {action} on {fid} {window}{tail}.",
     "Schedule {action} for {fid} {window}{tail}.",
     "Raise a work order for {action} on {fid} {window}{tail}.",
     "Arrange {action} on {fid} {window}{tail}.",
     "Get {action} booked for {fid} {window}{tail}.",
     "Please book {action} on {fid} {window}{tail}.",
     "Put in {action} for {fid} {window}{tail}.",
     "Set up {action} on {fid} {window}{tail}.",
     "Order {action} for {fid} {window}{tail}.",
     "Log a job for {action} on {fid} {window}{tail}.",
     "I need {action} on {fid} {window}{tail}.",
     "Can you book {action} for {fid} {window}{tail}?"],
    ["Create a work order for {action} on {fid} {window}{tail}.",
     "Have {action} scheduled on {fid} {window}{tail}.",
     "Sort out {action} for {fid} {window}{tail}."],
)

# The read/write boundary, carried by the verb. Same object -- brake pads, tyres,
# a battery -- asked about two ways. These are what `crosstool_nearmiss` samples,
# and they are the reason selection cannot be done on nouns alone.
READ_VERBS: tuple[list[str], list[str]] = (
    ["check", "look up", "show me", "what is", "report", "read out", "tell me",
     "get me a reading on", "query", "pull up"],
    ["give me a read on", "what's the current"],
)
WRITE_VERBS: tuple[list[str], list[str]] = (
    ["book", "schedule", "arrange", "raise a work order for", "put in a job for",
     "get someone to do", "order", "set up", "log a job for", "have someone do"],
    ["sort out", "organise"],
)

CLARIFY_ANSWER_T2 = (
    "Notifying the depot lead means naming which region the depot sits in, and I "
    "can't infer it from {fid}. Which one should I use: nax-1, nax-2, eux-4 or apc-7?"
)


# ---------------------------------------------------------------------------
# Repair policy for W1-W5
# ---------------------------------------------------------------------------

def repair(args: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    """Nearest valid work order, plus notes -- mirroring datagen.repair.

    Same governing principle: preserve the primary intent (which vehicle, what
    work) and adjust only the secondary modifiers. And the same single
    unrepairable case, deliberately placed on the rule that is shaped like tool
    1's R3 but triggers differently: notifying a depot lead requires a region,
    and no region is inferable from the request.
    """
    out = dict(args)
    notes: list[str] = []

    action = out.get("action")
    priority = out.get("priority", DEFAULTS["priority"])
    notify = out.get("notify", DEFAULTS["notify"])

    # W3 is unrepairable, and is the tool-2 analogue of tool 1's R3.
    if notify == "depot_lead" and "region" not in out:
        return None, ["depot-lead notification must name a region"]
    if notify != "depot_lead" and "region" in out:
        dropped = out.pop("region")
        notes.append(
            f"region {dropped} only applies when the depot lead is notified, so I dropped it")

    # W5 first: it constrains priority, which W1 and W4 then read.
    if action == "recalibrate" and priority != "routine":
        out.pop("priority", None)
        notes.append(
            f"calibration is a scheduled bench procedure and can't be expedited, "
            f"so I booked it at routine priority instead of {priority}")
        priority = "routine"

    # W1: an emergency must be schedulable as one. Tighten the window rather
    # than downgrade the priority -- the urgency is the primary intent.
    if priority == "emergency" and out.get("window", DEFAULTS["window"]) != "24h":
        asked = out.get("window", DEFAULTS["window"])
        out["window"] = "24h"
        notes.append(
            f"an emergency order has to start within 24 hours, so I brought the "
            f"window in from {asked} to 24h")

    # W2: only a replacement can reserve stock.
    if out.get("parts_hold") is True and action not in REPLACEMENT_ACTIONS:
        del out["parts_hold"]
        notes.append(
            f"a '{action}' job doesn't consume a part, so there's nothing to reserve "
            f"and I dropped the parts hold")

    # W4: spend above the standing cap needs emergency authority. Clamp rather
    # than escalate the priority, which would change what was asked for.
    cost_cap = out.get("cost_cap", DEFAULTS["cost_cap"])
    if cost_cap > 5000 and priority != "emergency":
        out["cost_cap"] = 5000
        notes.append(
            f"a spend cap above 5000 needs emergency authority, so I capped it at 5000")

    return canonicalize(out), notes


# ---------------------------------------------------------------------------
# Answer rendering
# ---------------------------------------------------------------------------

ACTION_LABEL = {
    "inspect": "an inspection",
    "replace_pads": "a brake pad replacement",
    "replace_tyres": "a tyre replacement",
    "battery_service": "a battery service",
    "oil_change": "an oil change",
    "recalibrate": "a recalibration",
}


def render_answer(args: dict[str, Any], result: dict[str, Any], notes: list[str]) -> str:
    label = ACTION_LABEL[args["action"]]
    priority = args.get("priority", DEFAULTS["priority"])
    body = (f"Booked {label} on {args['fleet_id']} as order {result['order_id']}, "
            f"at {priority} priority, starting in about {result['scheduled_in_hours']}h "
            f"and taking around {result['labour_hours']}h of labour.")
    if result.get("parts_reserved"):
        body += " Parts are reserved against the order."
    if notes:
        body = "Note that " + "; and ".join(notes) + ". " + body
    return body


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------

def _tail(args: dict[str, Any], split: str, rng: random.Random) -> str:
    """Render the optional modifiers as a trailing clause."""
    bits: list[str] = []
    priority = args.get("priority")
    if priority is not None and priority != DEFAULTS["priority"]:
        bits.append(_pick_phrase(PRIORITY_PHRASES, priority, split, rng))
    notify = args.get("notify")
    if notify is not None and notify != DEFAULTS["notify"]:
        bits.append(_pick_phrase(NOTIFY_PHRASES, notify, split, rng))
    elif notify == "depot_lead" and rng.random() < 0.5:
        bits.append(_pick_phrase(NOTIFY_PHRASES, "depot_lead", split, rng))
    if "region" in args:
        bits.append(rng.choice(REGION_PHRASES[args["region"]]))
    if args.get("parts_hold") is True:
        bits.append(rng.choice(_half(PARTS_HOLD_PHRASES, split)))
    if "cost_cap" in args and args["cost_cap"] != DEFAULTS["cost_cap"]:
        bits.append(rng.choice(_half(COST_CAP_PHRASES, split)).format(n=args["cost_cap"]))
    return (", " + ", ".join(bits)) if bits else ""


def sample_workorder(split: str, rng: random.Random, force_repair: bool = False) -> Example:
    """Build one work-order request and its gold call.

    `force_repair` biases toward a request that violates one of W1-W5, so the
    corpus teaches the repair policy rather than only the happy path -- exactly
    as `datagen.sample_query` does for R1-R5.
    """
    action = rng.choice(ACTIONS)
    priority = rng.choices(PRIORITIES, weights=[0.55, 0.30, 0.15])[0]
    window = rng.choice(WINDOWS)
    notify = rng.choices(NOTIFY, weights=[0.30, 0.45, 0.25])[0]

    args: dict[str, Any] = {"fleet_id": _fleet_id(split, rng), "action": action}
    if priority != DEFAULTS["priority"]:
        args["priority"] = priority
    if window != DEFAULTS["window"]:
        args["window"] = window
    if notify != DEFAULTS["notify"]:
        args["notify"] = notify

    # region accompanies depot_lead when the request is well-formed; withholding
    # it is what produces the clarify case below.
    if notify == "depot_lead":
        if force_repair and rng.random() < 0.45:
            pass  # leave region out -> unrepairable -> clarify
        else:
            args["region"] = rng.choice(list(REGION_PHRASES))
    elif force_repair and rng.random() < 0.20:
        args["region"] = rng.choice(list(REGION_PHRASES))  # region where it doesn't belong

    if rng.random() < (0.45 if force_repair else 0.25):
        args["parts_hold"] = True
    if rng.random() < (0.40 if force_repair else 0.15):
        args["cost_cap"] = rng.choice([2500, 4000, 7500, 9000, 12000])

    text_args = dict(args)
    fixed, notes = repair(args)

    fid = args["fleet_id"]
    action_phrase = _pick_phrase(ACTION_PHRASES, action, split, rng)
    window_phrase = _pick_phrase(WINDOW_PHRASES, window, split, rng)
    frame = rng.choice(_half(WO_FRAMES, split))
    text = frame.format(action=action_phrase, fid=fid, window=window_phrase,
                        tail=_tail(text_args, split, rng))

    if fixed is None:
        return Example(text=text, kind="clarify", gold_args=None,
                       answer=CLARIFY_ANSWER_T2.format(fid=fid), tool=TOOL_NAME)

    result = execute(fixed)
    kind = "repair" if notes else "positive"
    return Example(text=text, kind=kind, gold_args=fixed,
                   answer=render_answer(fixed, result, notes),
                   repair_notes=notes, tool=TOOL_NAME)


# Requests the write tool cannot serve at all. Kept small and canonical, as tool
# 1's negatives are: repetition here is useful supervision, not noise.
T2_NEGATIVE_GENERAL: tuple[list[str], list[str]] = (
    ["Cancel work order {wo} on {fid}.",
     "Reassign work order {wo} to another depot.",
     "How much did the last service on {fid} cost?",
     "Who signed off the last repair on {fid}?",
     "Order a replacement vehicle for {fid}.",
     "Invoice the customer for the work on {fid}.",
     "Change the labour rate for {fid}'s depot.",
     "Show me the service history for {fid}."],
    ["Refund the last work order on {fid}.",
     "Move {fid} to a different depot."],
)
T2_NEGATIVE_NEARMISS: tuple[list[str], list[str]] = (
    ["Book a paint respray on {fid} within a week.",
     "Schedule a windscreen replacement for {fid} within a week.",
     "Arrange an interior valet for {fid} inside three days.",
     "Book a software update for {fid} within a month.",
     "Schedule a driver training session for {fid}.",
     "Arrange an emissions retest for {fid} inside a week.",
     "Book a chassis weld on {fid} within three days.",
     "Get the upholstery repaired on {fid} within a month."],
    ["Book a headlight alignment on {fid} inside a week.",
     "Schedule a tow for {fid} within a day."],
)

T2_REFUSAL = (
    "I can only raise maintenance work orders for inspection, brake pad or tyre "
    "replacement, battery service, oil change and recalibration. {what} isn't "
    "something I can book."
)


def sample_negative_t2(split: str, neg_split: str, rng: random.Random) -> Example:
    """A request the work-order tool cannot serve."""
    nearmiss = rng.random() < 0.55
    bank = T2_NEGATIVE_NEARMISS if nearmiss else T2_NEGATIVE_GENERAL
    template = rng.choice(_half(bank, neg_split))
    fid = _fleet_id(split, rng)
    wo = "WO-" + "".join(rng.choice("0123456789ABCDEF") for _ in range(8))
    text = template.format(fid=fid, wo=wo)
    what = "That" if not nearmiss else "That kind of work"
    return Example(
        text=text,
        kind="negative_nearmiss" if nearmiss else "negative_general",
        gold_args=None,
        answer=T2_REFUSAL.format(what=what),
        tool=TOOL_NAME,
    )


# ---------------------------------------------------------------------------
# The selection boundary
# ---------------------------------------------------------------------------

# Objects both tools can be asked about, with the read metric and the write
# action that correspond. Selection has to come from the verb, not the noun.
CROSSTOOL_OBJECTS: list[tuple[str, str, str, str]] = [
    ("brake_wear", "replace_pads", "the brake pads", "the brake wear"),
    ("tyre_kpa", "replace_tyres", "the tyres", "the tyre pressure"),
    ("soc_pct", "battery_service", "the battery", "the state of charge"),
    ("fuel_pct", "oil_change", "the fluids", "the fuel level"),
    ("coolant_c", "inspect", "the cooling system", "the coolant temperature"),
]


def sample_crosstool(split: str, rng: random.Random) -> Example:
    """One request on the read/write boundary, phrased with a deciding verb.

    Half read, half write, over the same objects. A model that routes on the
    noun -- "brakes" -> whichever tool it saw brakes with most -- gets 50%.
    """
    metric, action, write_obj, read_obj = rng.choice(CROSSTOOL_OBJECTS)
    fid = _fleet_id(split, rng)
    want_write = rng.random() < 0.5

    if want_write:
        verb = rng.choice(_half(WRITE_VERBS, split))
        window = rng.choice(WINDOWS)
        window_phrase = _pick_phrase(WINDOW_PHRASES, window, split, rng)
        args: dict[str, Any] = {"fleet_id": fid, "action": action}
        if window != DEFAULTS["window"]:
            args["window"] = window
        # Vary the notification clause. An earlier draft ended every write item
        # with the same "with no notification" string, which let the phrase --
        # rather than the verb -- carry the routing decision and would have made
        # selection look solved when it was not.
        notify = rng.choices(NOTIFY, weights=[0.35, 0.35, 0.30])[0]
        if notify != DEFAULTS["notify"]:
            args["notify"] = notify
        if notify == "depot_lead":
            args["region"] = rng.choice(list(REGION_PHRASES))
        tail = _tail(args, split, rng)
        text = f"{verb.capitalize()} {write_obj} on {fid} {window_phrase}{tail}."
        fixed, notes = repair(args)
        result = execute(fixed)
        return Example(text=text, kind="crosstool_write", gold_args=fixed,
                       answer=render_answer(fixed, result, notes),
                       repair_notes=notes, tool=TOOL_NAME)

    # Read side: build the tool-1 call directly, so the gold names tool 1.
    from .datagen import DEFAULTS as T1_DEFAULTS
    from .datagen import _render_answer
    from .tool import TOOL_NAME as T1_NAME
    from .tool import canonicalize as t1_canon
    from .tool import execute as t1_execute

    from .datagen import HORIZON_PHRASES

    verb = rng.choice(_half(READ_VERBS, split))
    horizon = rng.choice(["1h", "6h", "24h", "7d"])
    # Phrased from tool 1's own bank rather than the raw enum code, so the read
    # side is as naturally worded as the write side and neither is identifiable
    # by its surface shape.
    horizon_phrase = _pick_phrase(HORIZON_PHRASES, horizon, split, rng)
    text = f"{verb.capitalize()} {read_obj} on {fid} {horizon_phrase}."
    args = t1_canon({"fleet_id": fid, "metric": metric, "horizon": horizon})
    result = t1_execute(args)
    return Example(text=text, kind="crosstool_read", gold_args=args,
                   answer=_render_answer(args, result, []), tool=T1_NAME)


# ---------------------------------------------------------------------------
# Split builders
# ---------------------------------------------------------------------------

def build_t2_split(n_query: int, n_negative: int, split: str, seed: int,
                   repair_fraction: float = 0.35, n_clarify: int = 0,
                   neg_split: str | None = None) -> list[Example]:
    """Tool-2 half of a split. Signature mirrors datagen.build_split."""
    rng = random.Random(seed)
    out: list[Example] = []
    seen: set[str] = set()

    guard = 0
    while len(out) < n_query and guard < n_query * 60:
        guard += 1
        ex = sample_workorder(split, rng, force_repair=rng.random() < repair_fraction)
        if ex.text in seen or ex.kind == "clarify":
            continue
        seen.add(ex.text)
        out.append(ex)

    clarified = 0
    guard = 0
    while clarified < n_clarify and guard < n_clarify * 200:
        guard += 1
        ex = sample_workorder(split, rng, force_repair=True)
        if ex.kind != "clarify" or ex.text in seen:
            continue
        seen.add(ex.text)
        out.append(ex)
        clarified += 1

    neg_split = neg_split or ("train" if split == "train" else "heldout")
    dedupe = split != "train"
    for _ in range(n_negative):
        ex = sample_negative_t2(split, neg_split, rng)
        if dedupe and ex.text in seen:
            continue
        seen.add(ex.text)
        out.append(ex)

    rng.shuffle(out)
    return out


def build_select_split(n: int, split: str, seed: int) -> list[Example]:
    """The read/write boundary split."""
    rng = random.Random(seed)
    out: list[Example] = []
    seen: set[str] = set()
    guard = 0
    while len(out) < n and guard < n * 60:
        guard += 1
        ex = sample_crosstool(split, rng)
        if ex.text in seen:
            continue
        seen.add(ex.text)
        out.append(ex)
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# Multi-turn: within tool 2, and across the two tools
# ---------------------------------------------------------------------------

T2_MULTI_FRAMES: tuple[list[str], list[str]] = (
    ["Book {items} on {fid} {window}, with no notification.",
     "Schedule {items} for {fid} {window}, notifying nobody.",
     "Raise work orders for {items} on {fid} {window}, no alerts.",
     "Arrange {items} on {fid} {window}, without notifying anyone.",
     "I need {items} done on {fid} {window}, skip the notifications.",
     "Put in jobs for {items} on {fid} {window}, nobody needs telling."],
    ["Create work orders for {items} on {fid} {window}, alerts off.",
     "Get {items} booked on {fid} {window}, tell no one."],
)

T2_MULTI_FLEET_FRAMES: tuple[list[str], list[str]] = (
    ["Book {action} on {items} {window}, with no notification.",
     "Schedule {action} across {items} {window}, notifying nobody.",
     "Arrange {action} for {items} {window}, no alerts.",
     "I need {action} on {items} {window}, skip notifications."],
    ["Raise {action} for each of {items} {window}, tell no one.",
     "Get {action} booked on {items} {window}, alerts off."],
)


def _join_phrases(parts: list[str]) -> str:
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def sample_multi_workorder(split: str, rng: random.Random) -> Example:
    """A request needing two to four work orders.

    Two shapes, mirroring tool 1's compound frames: several actions on one
    fleet, or one action across several fleets. `notify` is pinned to "none" so
    the trace exercises sequencing rather than re-testing W3 on every call.
    """
    arity = rng.choices([2, 3, 4], weights=[0.50, 0.30, 0.20])[0]
    window = rng.choice(WINDOWS)
    window_phrase = _pick_phrase(WINDOW_PHRASES, window, split, rng)

    calls: list[dict[str, Any]] = []
    if rng.random() < 0.6:
        actions = rng.sample(ACTIONS, arity)
        fid = _fleet_id(split, rng)
        items = _join_phrases([_pick_phrase(ACTION_PHRASES, a, split, rng) for a in actions])
        frame = rng.choice(_half(T2_MULTI_FRAMES, split))
        text = frame.format(items=items, fid=fid, window=window_phrase)
        for a in actions:
            args: dict[str, Any] = {"fleet_id": fid, "action": a, "notify": "none"}
            if window != DEFAULTS["window"]:
                args["window"] = window
            calls.append(canonicalize(args))
    else:
        action = rng.choice(ACTIONS)
        fids = [_fleet_id(split, rng) for _ in range(arity)]
        items = _join_phrases(fids)
        frame = rng.choice(_half(T2_MULTI_FLEET_FRAMES, split))
        text = frame.format(action=_pick_phrase(ACTION_PHRASES, action, split, rng),
                            items=items, window=window_phrase)
        for f in fids:
            args = {"fleet_id": f, "action": action, "notify": "none"}
            if window != DEFAULTS["window"]:
                args["window"] = window
            calls.append(canonicalize(args))

    results = [execute(c) for c in calls]
    lines = [f"{ACTION_LABEL[c['action']]} on {c['fleet_id']} as {r['order_id']} "
             f"(about {r['scheduled_in_hours']}h out)"
             for c, r in zip(calls, results)]
    answer = f"Booked {len(calls)} orders: " + _join_phrases(lines) + "."
    return Example(text=text, kind="multi", gold_args=calls[0], answer=answer,
                   gold_calls=calls, tool=TOOL_NAME)


# `{reads}` and `{writes}` each take a natural-language list, so one frame serves
# any arity: a two-call trace and a five-call trace read the same way.
CROSSTOOL_MULTI_FRAMES: tuple[list[str], list[str]] = (
    ["Check {reads} on {fid} {horizon}, then book {writes} {window}, no notifications.",
     "Look up {reads} for {fid} {horizon} and schedule {writes} {window}, notifying nobody.",
     "Read {reads} on {fid} {horizon}, then raise work orders for {writes} {window}, no alerts.",
     "Pull {reads} for {fid} {horizon} and arrange {writes} {window}, tell no one.",
     "Get {reads} on {fid} {horizon}, then put in {writes} {window}, skip notifications.",
     "Review {reads} for {fid} {horizon} and book {writes} {window}, nobody needs telling."],
    ["Report {reads} for {fid} {horizon}, then get {writes} booked {window}, alerts off.",
     "Fetch {reads} on {fid} {horizon} and organise {writes} {window}, tell no one."],
)

# How many calls a cross-tool trace needs, and how they split between reading
# and writing. Weighted toward four and five: two-call switches already exist in
# quantity as crosstool_read/crosstool_write items and as tool-1 `multi`, and
# the open question is whether a model can hold both interfaces across a longer
# sequence, not whether it can switch once. Shorter arities stay in the mix so
# the model does not learn "cross-tool implies at least four calls".
CROSSTOOL_ARITY_WEIGHTS = ((2, 0.10), (3, 0.15), (4, 0.42), (5, 0.33))
CROSSTOOL_SPLITS = {2: [(1, 1)], 3: [(1, 2), (2, 1)],
                    4: [(2, 2)], 5: [(2, 3), (3, 2)]}


def sample_crosstool_multi(split: str, rng: random.Random) -> Example:
    """Read on tool 1, then write on tool 2, in one trace of two to five calls.

    The genuinely agentic shape: gather, then act. Deliberately *unconditional*
    -- "check X and Y, then book P and Q", not "book P if X exceeds a threshold"
    -- so it tests carrying two schemas through one sequence rather than
    reasoning over a tool result, which is a separate capability and would
    confound the interference measurement round 5 exists to make.

    Reads come first and writes after. That is the natural phrasing and also the
    harder ordering: the model has to switch interfaces mid-trace and then not
    switch back, having just emitted several calls in the other schema.
    """
    from .datagen import HORIZON_PHRASES, _render_answer
    from .tool import TOOL_NAME as T1_NAME
    from .tool import canonicalize as t1_canon
    from .tool import execute as t1_execute

    arity = rng.choices([a for a, _ in CROSSTOOL_ARITY_WEIGHTS],
                        weights=[w for _, w in CROSSTOOL_ARITY_WEIGHTS])[0]
    n_read, n_write = rng.choice(CROSSTOOL_SPLITS[arity])

    objects = rng.sample(CROSSTOOL_OBJECTS, max(n_read, n_write))
    fid = _fleet_id(split, rng)
    horizon = rng.choice(["6h", "24h", "7d", "30d"])
    window = rng.choice(WINDOWS)

    read_objs = objects[:n_read]
    write_objs = objects[:n_write]

    calls: list[dict[str, Any]] = []
    tools: list[str] = []
    for metric, _a, _w, _r in read_objs:
        calls.append(t1_canon({"fleet_id": fid, "metric": metric, "horizon": horizon}))
        tools.append(T1_NAME)
    for _m, action, _w, _r in write_objs:
        args: dict[str, Any] = {"fleet_id": fid, "action": action, "notify": "none"}
        if window != DEFAULTS["window"]:
            args["window"] = window
        calls.append(canonicalize(args))
        tools.append(TOOL_NAME)

    frame = rng.choice(_half(CROSSTOOL_MULTI_FRAMES, split))
    text = frame.format(
        reads=_join_phrases([r for _m, _a, _w, r in read_objs]),
        fid=fid,
        horizon=_pick_phrase(HORIZON_PHRASES, horizon, split, rng),
        writes=_join_phrases([_pick_phrase(ACTION_PHRASES, a, split, rng)
                              for _m, a, _w, _r in write_objs]),
        window=_pick_phrase(WINDOW_PHRASES, window, split, rng),
    )

    parts: list[str] = []
    for call, tool_name in zip(calls, tools):
        if tool_name == T1_NAME:
            parts.append(_render_answer(call, t1_execute(call), []))
        else:
            parts.append(render_answer(call, execute(call), []))

    return Example(text=text, kind="multi_crosstool", gold_args=calls[0],
                   answer=" ".join(parts), gold_calls=calls,
                   tool=T1_NAME, gold_tools=tools)


def build_multi_t2_split(n: int, split: str, seed: int) -> list[Example]:
    rng = random.Random(seed)
    out, seen = [], set()
    guard = 0
    while len(out) < n and guard < n * 60:
        guard += 1
        ex = sample_multi_workorder(split, rng)
        if ex.text in seen:
            continue
        seen.add(ex.text)
        out.append(ex)
    return out


def build_crosstool_multi_split(n: int, split: str, seed: int) -> list[Example]:
    rng = random.Random(seed)
    out, seen = [], set()
    guard = 0
    while len(out) < n and guard < n * 60:
        guard += 1
        ex = sample_crosstool_multi(split, rng)
        if ex.text in seen:
            continue
        seen.add(ex.text)
        out.append(ex)
    return out
