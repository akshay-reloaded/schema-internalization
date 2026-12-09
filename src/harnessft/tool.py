"""
The custom tool under study: `stratos_fleet_query`.

This tool is deliberately synthetic. Its name, parameter names, enum vocabularies
and — most importantly — its *conditional business rules* are arbitrary design
choices that cannot be inferred from pretraining. That makes it a clean probe for
the question this experiment asks:

    Can a tool's schema AND its procedural constraints be moved out of the prompt
    and into model weights, without loss of task accuracy?

The rules (R1-R5 below) are the scientifically interesting payload. A flat schema
is mostly guessable from a good parameter name; a conditional rule like "p95
aggregation requires a horizon of at least 24h" is not. Rules are what normally
force a long natural-language description into every single request.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

TOOL_NAME = "stratos_fleet_query"

FLEET_ID_RE = re.compile(r"^FL-[A-Z]{3}-\d{4}$")

METRICS = ["fuel_pct", "coolant_c", "tyre_kpa", "odo_km", "soc_pct", "load_kg", "brake_wear"]
HORIZONS = ["15m", "1h", "6h", "24h", "7d", "30d"]
AGGS = ["min", "max", "mean", "p50", "p95", "last"]
REGIONS = ["nax-1", "nax-2", "eux-4", "apc-7"]
SCOPES = ["vehicle", "fleet", "depot"]
UNIT_SYSTEMS = ["metric", "imperial"]

# Horizons considered "long" — i.e. carrying enough samples for percentile aggs.
LONG_HORIZONS = {"24h", "7d", "30d"}

DEFAULTS: dict[str, Any] = {
    "agg": "last",
    "scope": "vehicle",
    "include_offline": False,
    "limit": 50,
    "unit_system": "metric",
}

REQUIRED = ["fleet_id", "metric", "horizon"]


# --------------------------------------------------------------------------
# JSON schema — this is the artifact we are trying to delete from the prompt.
# --------------------------------------------------------------------------

TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Query the Stratos fleet telemetry warehouse for vehicle sensor "
            "readings. Returns aggregated time-series values for a given metric "
            "over a retention horizon. Use for any question about vehicle or "
            "fleet sensor state, wear, charge, load or mileage."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "fleet_id": {
                    "type": "string",
                    "pattern": "^FL-[A-Z]{3}-\\d{4}$",
                    "description": (
                        "Stratos fleet identifier. Always of the form FL-XXX-0000 "
                        "where XXX is a three-letter uppercase depot code and 0000 "
                        "is a four-digit fleet number."
                    ),
                },
                "metric": {
                    "type": "string",
                    "enum": METRICS,
                    "description": (
                        "Sensor channel to read. fuel_pct = fuel tank percentage; "
                        "coolant_c = engine coolant temperature in Celsius; "
                        "tyre_kpa = tyre pressure in kilopascals; odo_km = odometer "
                        "in kilometres; soc_pct = battery state of charge percentage; "
                        "load_kg = cargo load in kilograms; brake_wear = brake pad "
                        "wear index from 0.0 (new) to 1.0 (replace now)."
                    ),
                },
                "horizon": {
                    "type": "string",
                    "enum": HORIZONS,
                    "description": (
                        "Retention window to aggregate over, counting back from now."
                    ),
                },
                "agg": {
                    "type": "string",
                    "enum": AGGS,
                    "default": "last",
                    "description": (
                        "Aggregation applied across the horizon. 'last' returns the "
                        "most recent reading only."
                    ),
                },
                "region": {
                    "type": "string",
                    "enum": REGIONS,
                    "description": (
                        "Stratos datacentre region holding the depot's shard. Only "
                        "meaningful for depot-scoped queries."
                    ),
                },
                "scope": {
                    "type": "string",
                    "enum": SCOPES,
                    "default": "vehicle",
                    "description": (
                        "Granularity of the query. 'vehicle' reads one vehicle's "
                        "series; 'fleet' rolls up every vehicle in the fleet; "
                        "'depot' rolls up every fleet at the depot."
                    ),
                },
                "include_offline": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Whether vehicles that have not reported in the horizon are "
                        "counted in the rollup."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                    "default": 50,
                    "description": "Maximum number of series rows to return.",
                },
                "unit_system": {
                    "type": "string",
                    "enum": UNIT_SYSTEMS,
                    "default": "metric",
                    "description": "Unit system for the returned values.",
                },
            },
            "required": REQUIRED,
            "additionalProperties": False,
        },
    },
}

# --------------------------------------------------------------------------
# Conditional business rules. In a schema-in-prompt harness these must be
# restated on every request as prose, because JSON Schema cannot express them
# in a way small models reliably honour.
# --------------------------------------------------------------------------

TOOL_RULES = """Constraints on stratos_fleet_query (all are enforced server-side; \
a violating call is rejected):
R1. agg of "p50" or "p95" requires horizon of "24h", "7d" or "30d". Percentile \
aggregation over a shorter horizon has too few samples and is refused.
R2. include_offline may only be true when scope is "fleet". Vehicle- and \
depot-scoped queries reject it.
R3. region is required when scope is "depot", and must be omitted otherwise.
R4. limit may only exceed 100 when scope is "fleet".
R5. metric "brake_wear" only supports agg of "last" or "max"; it is a monotonic \
wear index and other aggregations are meaningless."""


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:  # pragma: no cover - convenience
        return self.ok


def validate_args(args: dict[str, Any]) -> ValidationResult:
    """Validate a candidate tool call against the schema and rules R1-R5."""
    errors: list[str] = []

    if not isinstance(args, dict):
        return ValidationResult(False, ["arguments must be a JSON object"])

    unknown = set(args) - set(TOOL_SCHEMA["function"]["parameters"]["properties"])
    for key in sorted(unknown):
        errors.append(f"unknown parameter: {key}")

    for key in REQUIRED:
        if key not in args:
            errors.append(f"missing required parameter: {key}")

    fleet_id = args.get("fleet_id")
    if "fleet_id" in args:
        if not isinstance(fleet_id, str) or not FLEET_ID_RE.match(fleet_id):
            errors.append(f"fleet_id malformed: {fleet_id!r} (expected FL-XXX-0000)")

    def _enum(key: str, allowed: list[str]) -> None:
        if key in args and args[key] not in allowed:
            errors.append(f"{key} must be one of {allowed}, got {args[key]!r}")

    _enum("metric", METRICS)
    _enum("horizon", HORIZONS)
    _enum("agg", AGGS)
    _enum("region", REGIONS)
    _enum("scope", SCOPES)
    _enum("unit_system", UNIT_SYSTEMS)

    if "include_offline" in args and not isinstance(args["include_offline"], bool):
        errors.append("include_offline must be a boolean")

    limit = args.get("limit")
    if "limit" in args:
        if not isinstance(limit, int) or isinstance(limit, bool):
            errors.append("limit must be an integer")
        elif not (1 <= limit <= 500):
            errors.append(f"limit out of range 1..500: {limit}")

    # Resolve effective values (defaults applied) for rule checking.
    agg = args.get("agg", DEFAULTS["agg"])
    scope = args.get("scope", DEFAULTS["scope"])
    horizon = args.get("horizon")
    metric = args.get("metric")
    include_offline = args.get("include_offline", DEFAULTS["include_offline"])
    eff_limit = limit if isinstance(limit, int) and not isinstance(limit, bool) else DEFAULTS["limit"]

    # R1 — percentile aggregation needs a long horizon.
    if agg in ("p50", "p95") and horizon in HORIZONS and horizon not in LONG_HORIZONS:
        errors.append(f"R1: agg={agg!r} requires horizon in {sorted(LONG_HORIZONS)}, got {horizon!r}")

    # R2 — include_offline is fleet-only.
    if include_offline is True and scope != "fleet":
        errors.append(f"R2: include_offline=true requires scope='fleet', got {scope!r}")

    # R3 — region iff depot scope.
    if scope == "depot" and "region" not in args:
        errors.append("R3: region is required when scope='depot'")
    if scope != "depot" and "region" in args:
        errors.append(f"R3: region must be omitted when scope={scope!r}")

    # R4 — big limits are fleet-only.
    if eff_limit > 100 and scope != "fleet":
        errors.append(f"R4: limit={eff_limit} exceeds 100, which requires scope='fleet'")

    # R5 — brake_wear supports only last/max.
    if metric == "brake_wear" and agg not in ("last", "max"):
        errors.append(f"R5: metric='brake_wear' only supports agg 'last' or 'max', got {agg!r}")

    return ValidationResult(not errors, errors)


def canonicalize(args: dict[str, Any]) -> dict[str, Any]:
    """Apply defaults and drop redundant explicit defaults, for fair comparison.

    Two calls that differ only in whether an optional parameter was stated
    explicitly at its default value are semantically identical, so evaluation
    compares canonical forms.
    """
    out = dict(args)
    for key, value in DEFAULTS.items():
        if key in out and out[key] == value:
            del out[key]
    return dict(sorted(out.items()))


def execute(args: dict[str, Any]) -> dict[str, Any]:
    """Deterministic simulated backend.

    Values are derived from a hash of the canonical arguments, so the same call
    always yields the same reading. This keeps whole agentic traces reproducible
    without a live service.
    """
    verdict = validate_args(args)
    if not verdict.ok:
        return {"status": "error", "errors": verdict.errors}

    canon = canonicalize(args)
    seed = int(hashlib.sha256(json.dumps(canon, sort_keys=True).encode()).hexdigest()[:12], 16)

    metric = args["metric"]
    ranges = {
        "fuel_pct": (4.0, 99.0, 1),
        "coolant_c": (61.0, 114.0, 1),
        "tyre_kpa": (180.0, 340.0, 0),
        "odo_km": (1200.0, 486000.0, 0),
        "soc_pct": (3.0, 100.0, 1),
        "load_kg": (0.0, 24000.0, 0),
        "brake_wear": (0.02, 0.98, 2),
    }
    lo, hi, places = ranges[metric]
    value = round(lo + (seed % 10_000) / 10_000 * (hi - lo), places)
    if places == 0:
        value = int(value)

    scope = args.get("scope", DEFAULTS["scope"])
    n_rows = 1 if scope == "vehicle" else 1 + seed % min(args.get("limit", DEFAULTS["limit"]), 40)

    units = {
        "fuel_pct": "%", "coolant_c": "degC", "tyre_kpa": "kPa", "odo_km": "km",
        "soc_pct": "%", "load_kg": "kg", "brake_wear": "index", 
    }[metric]
    if args.get("unit_system", DEFAULTS["unit_system"]) == "imperial":
        conv = {"coolant_c": ("degF", lambda v: round(v * 9 / 5 + 32, 1)),
                "tyre_kpa": ("psi", lambda v: round(v * 0.145038, 1)),
                "odo_km": ("mi", lambda v: int(v * 0.621371)),
                "load_kg": ("lb", lambda v: int(v * 2.20462))}
        if metric in conv:
            units, fn = conv[metric]
            value = fn(value)

    return {
        "status": "ok",
        "fleet_id": args["fleet_id"],
        "metric": metric,
        "agg": args.get("agg", DEFAULTS["agg"]),
        "horizon": args["horizon"],
        "scope": scope,
        "value": value,
        "units": units,
        "rows": n_rows,
        "offline_excluded": (not args.get("include_offline", DEFAULTS["include_offline"]))
        and scope != "vehicle",
    }
