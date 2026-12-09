"""The second tool under study: `stratos_workorder_create`.

Tool 1 (`stratos_fleet_query`) reads telemetry. This one *writes*: it books a
maintenance work order against a fleet. The pairing is deliberate on three axes,
each of which the single-tool experiment could not test.

**Selection.** Both tools take `fleet_id` from the same namespace and are asked
about in the same domain vocabulary. A request that names a fleet and a component
could plausibly route to either -- "check the brake wear on FL-LDN-3781" reads,
"sort out the brakes on FL-LDN-3781" writes. Choosing between them is a capability
the one-tool corpus never exercised, because there was nothing to choose.

**Interference.** Two of the five rules here are deliberately *shaped like* rules
from tool 1 but trigger on different conditions:

    R1 (tool 1)  agg p50/p95 requires a LONG horizon (24h+)
    W1 (tool 2)  priority "emergency" requires a SHORT window (24h only)

    R3 (tool 1)  region required when scope == "depot"
    W3 (tool 2)  region required when notify == "depot_lead"

`region` is the same parameter name drawing from the same enum in both tools,
gated by a different condition in each. If internalising two interfaces causes
them to bleed into one another in weight space, this is where it shows: the model
will apply the right rule shape under the wrong trigger. A validator catches it
mechanically, which is the property that made tool 1 a usable probe.

**Consequence asymmetry.** A wrong read costs a wasted call. A wrong write books
labour against a vehicle. Restraint -- the capability §6.7 found converges last --
matters more here, and the same abstention/clarification classes now carry a cost
that a reader can weigh.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .tool import FLEET_ID_RE, REGIONS, ValidationResult

TOOL_NAME = "stratos_workorder_create"

ACTIONS = [
    "inspect",
    "replace_pads",
    "replace_tyres",
    "battery_service",
    "oil_change",
    "recalibrate",
]
PRIORITIES = ["routine", "urgent", "emergency"]
WINDOWS = ["24h", "72h", "7d", "30d"]
NOTIFY = ["owner", "depot_lead", "none"]

# Actions that consume a physical part, and so can reserve stock.
REPLACEMENT_ACTIONS = {"replace_pads", "replace_tyres", "battery_service"}

DEFAULTS: dict[str, Any] = {
    "priority": "routine",
    "window": "7d",
    "parts_hold": False,
    "notify": "depot_lead",
    "cost_cap": 5000,
}

REQUIRED = ["fleet_id", "action"]


TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Create a maintenance work order against a Stratos fleet. Books "
            "labour and optionally reserves parts. Use for any request to "
            "schedule, book, arrange or raise maintenance, service, inspection "
            "or replacement work. This writes to the maintenance system."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "fleet_id": {
                    "type": "string",
                    "pattern": "^FL-[A-Z]{3}-\\d{4}$",
                    "description": (
                        "Stratos fleet identifier, of the form FL-XXX-0000 where "
                        "XXX is a three-letter uppercase depot code."
                    ),
                },
                "action": {
                    "type": "string",
                    "enum": ACTIONS,
                    "description": (
                        "Work to perform. 'inspect' is diagnostic only; "
                        "'replace_pads', 'replace_tyres' and 'battery_service' "
                        "consume parts; 'oil_change' is routine servicing; "
                        "'recalibrate' is a scheduled sensor calibration."
                    ),
                },
                "priority": {
                    "type": "string",
                    "enum": PRIORITIES,
                    "description": "Scheduling priority. Defaults to 'routine'.",
                },
                "window": {
                    "type": "string",
                    "enum": WINDOWS,
                    "description": (
                        "Deadline by which the work must start. Defaults to '7d'."
                    ),
                },
                "region": {
                    "type": "string",
                    "enum": REGIONS,
                    "description": (
                        "Scheduling region shard. Required only when notifying a "
                        "depot lead, who is region-scoped."
                    ),
                },
                "parts_hold": {
                    "type": "boolean",
                    "description": (
                        "Reserve the required parts against the order. Defaults "
                        "to false."
                    ),
                },
                "notify": {
                    "type": "string",
                    "enum": NOTIFY,
                    "description": "Who to notify on booking. Defaults to 'depot_lead'.",
                },
                "cost_cap": {
                    "type": "integer",
                    "minimum": 0,
                    "description": (
                        "Upper bound on authorised spend for the order, in "
                        "currency units. Defaults to 5000."
                    ),
                },
            },
            "required": REQUIRED,
            "additionalProperties": False,
        },
    },
}


TOOL_RULES = """Constraints on stratos_workorder_create (all are enforced \
server-side; a violating call is rejected):
W1. priority "emergency" requires window "24h". An emergency order scheduled \
further out is refused, because it would not be dispatched as an emergency.
W2. parts_hold may only be true for actions that consume a part: \
"replace_pads", "replace_tyres" or "battery_service". Other actions reject it.
W3. region is required when notify is "depot_lead", and must be omitted \
otherwise. Depot leads are region-scoped; owners and no-notify orders are not.
W4. cost_cap may only exceed 5000 when priority is "emergency".
W5. action "recalibrate" only supports priority "routine". Calibration is a \
scheduled bench procedure and cannot be expedited."""


def validate_args(args: dict[str, Any]) -> ValidationResult:
    """Check a proposed call against the schema and W1-W5.

    Mirrors tool.validate_args in structure and in return type, so the harness
    and the evaluator can treat the two tools interchangeably.
    """
    errors: list[str] = []

    allowed = set(TOOL_SCHEMA["function"]["parameters"]["properties"])
    for key in args:
        if key not in allowed:
            errors.append(f"unknown parameter {key!r}")

    for key in REQUIRED:
        if key not in args:
            errors.append(f"missing required parameter {key!r}")

    fleet_id = args.get("fleet_id")
    if fleet_id is not None and not (
        isinstance(fleet_id, str) and FLEET_ID_RE.match(fleet_id)
    ):
        errors.append(f"fleet_id {fleet_id!r} does not match ^FL-[A-Z]{{3}}-\\d{{4}}$")

    for key, options in (
        ("action", ACTIONS),
        ("priority", PRIORITIES),
        ("window", WINDOWS),
        ("region", REGIONS),
        ("notify", NOTIFY),
    ):
        value = args.get(key)
        if value is not None and value not in options:
            errors.append(f"{key} {value!r} not in {options}")

    parts_hold = args.get("parts_hold", DEFAULTS["parts_hold"])
    if not isinstance(parts_hold, bool):
        errors.append(f"parts_hold must be boolean, got {parts_hold!r}")

    cost_cap = args.get("cost_cap", DEFAULTS["cost_cap"])
    if not isinstance(cost_cap, int) or isinstance(cost_cap, bool) or cost_cap < 0:
        errors.append(f"cost_cap must be a non-negative integer, got {cost_cap!r}")
        cost_cap = DEFAULTS["cost_cap"]

    # Effective values, so a rule fires the same way whether a parameter was
    # stated explicitly or left to its default.
    action = args.get("action")
    priority = args.get("priority", DEFAULTS["priority"])
    window = args.get("window", DEFAULTS["window"])
    notify = args.get("notify", DEFAULTS["notify"])

    # W1 — an emergency must be schedulable as one.
    if priority == "emergency" and window != "24h":
        errors.append(f"W1: priority='emergency' requires window='24h', got {window!r}")

    # W2 — only a replacement can reserve stock.
    if parts_hold is True and action not in REPLACEMENT_ACTIONS:
        errors.append(
            f"W2: parts_hold=true requires a replacement action "
            f"{sorted(REPLACEMENT_ACTIONS)}, got {action!r}"
        )

    # W3 — region iff a depot lead is notified. Same shape as tool 1's R3, and a
    # different trigger; see the module docstring.
    if notify == "depot_lead" and "region" not in args:
        errors.append("W3: region is required when notify='depot_lead'")
    if notify != "depot_lead" and "region" in args:
        errors.append(f"W3: region must be omitted when notify={notify!r}")

    # W4 — spend above the standing cap needs emergency authority.
    if cost_cap > 5000 and priority != "emergency":
        errors.append(
            f"W4: cost_cap={cost_cap} exceeds 5000, which requires priority='emergency'"
        )

    # W5 — calibration cannot be expedited.
    if action == "recalibrate" and priority != "routine":
        errors.append(
            f"W5: action='recalibrate' only supports priority='routine', got {priority!r}"
        )

    return ValidationResult(not errors, errors)


def canonicalize(args: dict[str, Any]) -> dict[str, Any]:
    """Drop optional parameters stated at their default value, then sort.

    Same contract as tool.canonicalize: two calls that differ only in whether an
    optional parameter was named explicitly at its default are the same call.
    """
    out = dict(args)
    for key, value in DEFAULTS.items():
        if key in out and out[key] == value:
            del out[key]
    return dict(sorted(out.items()))


def execute(args: dict[str, Any]) -> dict[str, Any]:
    """Deterministic simulated backend.

    A write in name only: the order id and scheduled slot are derived from a hash
    of the canonical arguments, so replaying a trace books the "same" order and
    whole agentic traces stay reproducible without a live service. Nothing
    persists between calls, which also means the corpus cannot accidentally
    encode ordering effects.
    """
    verdict = validate_args(args)
    if not verdict.ok:
        return {"status": "error", "errors": verdict.errors}

    canon = canonicalize(args)
    seed = int(hashlib.sha256(json.dumps(canon, sort_keys=True).encode()).hexdigest()[:12], 16)

    priority = args.get("priority", DEFAULTS["priority"])
    window = args.get("window", DEFAULTS["window"])
    action = args["action"]

    # Lead time is bounded by the requested window and shortened by priority.
    window_hours = {"24h": 24, "72h": 72, "7d": 168, "30d": 720}[window]
    urgency_divisor = {"routine": 1, "urgent": 3, "emergency": 12}[priority]
    lead_hours = max(1, (1 + seed % window_hours) // urgency_divisor)

    labour_hours = {
        "inspect": 1,
        "oil_change": 2,
        "recalibrate": 2,
        "replace_pads": 3,
        "replace_tyres": 4,
        "battery_service": 5,
    }[action]

    order_id = "WO-" + hashlib.sha256(
        json.dumps(canon, sort_keys=True).encode()
    ).hexdigest()[:8].upper()

    return {
        "status": "ok",
        "order_id": order_id,
        "fleet_id": args["fleet_id"],
        "action": action,
        "priority": priority,
        "scheduled_in_hours": lead_hours,
        "labour_hours": labour_hours,
        "parts_reserved": bool(args.get("parts_hold", DEFAULTS["parts_hold"])),
        "cost_cap": args.get("cost_cap", DEFAULTS["cost_cap"]),
        "notified": args.get("notify", DEFAULTS["notify"]),
    }
