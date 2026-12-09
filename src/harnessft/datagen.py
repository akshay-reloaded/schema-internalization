"""Synthetic corpus generation for the schema-internalization experiment.

Design commitments that make the resulting numbers meaningful:

1. Surface forms are *partitioned*, not merely sampled. Every phrase bank and
   sentence frame is split into a train half and a held-out half. The paraphrase
   test set is built exclusively from held-out halves, so a model that merely
   memorised training strings scores near zero on it.

2. Fleet identifiers are partitioned the same way, so the test sets probe
   whether the model learned the *pattern* FL-XXX-0000 rather than a lookup
   table of seen identifiers.

3. Negatives are included by construction, and half of them are deliberate
   near-misses: fleet-domain questions the tool genuinely cannot answer. Baking
   a tool into weights creates a real risk of over-triggering, and a corpus
   without hard negatives would hide it.

4. Requests that would map to a rule-violating call are kept, paired with a
   deterministic repair policy. These are the examples that carry the
   conditional knowledge R1-R5, which is the part a prompt cannot cheaply
   compress.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any, Iterable

from .tool import (
    AGGS, DEFAULTS, HORIZONS, LONG_HORIZONS, METRICS, REGIONS, SCOPES,
    TOOL_NAME, canonicalize, execute, validate_args,
)

# ---------------------------------------------------------------------------
# Surface-form banks. Each is (train_half, heldout_half).
#
# The train halves were expanded ~4x in round 2. Round 1 gave each enum value
# only 2-3 training phrasings --  appeared as "the average" or "the
# mean" and nothing else, across ~2,200 traces -- so the model memorised those
# strings instead of learning what averaging sounds like, and lost 43 points on
# held-out wording (paper section 6.4). Corpus size is unchanged: a larger bank
# changes which phrasings are sampled, not how many records are emitted.
#
# The held-out halves are deliberately NOT expanded and must stay byte-identical.
# test_para is built from them, so freezing them keeps round 2 directly
# comparable with the round 1 numbers in section 6. The halves are meant to be
# lopsided; do not "balance" them.
# ---------------------------------------------------------------------------


METRIC_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    'fuel_pct': (['fuel level', 'fuel percentage', 'fuel reading', 'fuel gauge reading', 'fuel quantity', 'fuel status', 'fuel content', 'tank reading', 'fuel fill level', 'fuel percentage reading'],
     ['tank level', 'remaining fuel', 'diesel level']),
    'coolant_c': (['coolant temperature', 'engine coolant temp', 'coolant reading', 'coolant temp', 'engine coolant temperature', 'cooling system temperature', 'coolant heat reading', 'engine cooling temperature', 'coolant thermal reading', 'coolant level in degrees'],
     ['engine temperature', 'coolant temperature reading', 'radiator temperature']),
    'tyre_kpa': (['tyre pressure', 'tire pressure', 'tyre inflation', 'tyre pressure reading', 'tire inflation', 'tyre kPa reading', 'wheel inflation', 'tyre air pressure', 'tire pressure reading', 'tyre inflation reading'],
     ['wheel inflation pressure', 'wheel pressure', 'tire inflation level']),
    'odo_km': (['odometer', 'mileage', 'distance travelled', 'odometer value', 'accumulated mileage', 'distance covered', 'kilometres travelled', 'recorded mileage', 'travelled distance', 'odometer count'],
     ['kilometres on the clock', 'total distance covered', 'odometer reading']),
    'soc_pct': (['state of charge', 'battery charge', 'battery level', 'charge state', 'battery percentage', 'state-of-charge reading', 'battery charge level', 'cell charge level', 'charge percentage', 'battery charge state'],
     ['charge level', 'remaining charge', 'battery state of charge']),
    'load_kg': (['cargo load', 'load weight', 'cargo weight', 'load mass', 'cargo mass', 'carried load', 'load reading', 'cargo tonnage', 'loaded weight', 'cargo load weight'],
     ['onboard cargo mass', 'payload weight', 'freight weight']),
    'brake_wear': (['brake wear', 'brake pad wear', 'brake wear index', 'pad wear', 'brake wear reading', 'brake pad wear index', 'brake wear figure', 'pad wear reading', 'brake pad wear level', 'brake wear measurement'],
     ['pad wear index', 'brake pad condition', 'pad wear level']),
}


AGG_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    'min': (['the minimum', 'the lowest', 'the least', 'the minimum value of', 'the lowest recorded', 'the bottom', 'the lowest reading for', 'the minimum reading for', 'the least of', 'the lowest figure for'],
     ['the smallest recorded', 'the floor value of']),
    'max': (['the maximum', 'the highest', 'the greatest', 'the maximum value of', 'the highest recorded', 'the top', 'the highest reading for', 'the maximum reading for', 'the greatest of', 'the highest figure for'],
     ['the peak', 'the largest recorded']),
    'mean': (['the average', 'the mean', 'the arithmetic mean', 'the mean of', 'the average reading for', 'the mean reading for', 'the averaged', 'the mean figure for', 'the average across samples of', 'the running average of'],
     ['the typical', 'the average value of']),
    'p50': (['the median', 'the 50th percentile', 'the median value of', 'the middle value of', 'the 50th-percentile', 'the median reading for', 'the halfway point of', 'the median figure for', 'the 50-percentile', 'the median across samples of'],
     ['the midpoint value of', 'the p50']),
    'p95': (['the 95th percentile', 'the p95', 'the 95th-percentile value of', 'the ninety-fifth percentile', 'the 95pc', 'the 95th-percentile reading for', 'the p95 value of', 'the 95th percentile of', 'the p95 figure for', 'the ninety-fifth-percentile'],
     ['the 95th-percentile figure for', 'the top-5% threshold of']),
    'last': (['the current', 'the latest', 'the present', 'the live', 'the up-to-date', 'the current reading for', 'the latest reading for', 'the instantaneous', 'the as-of-now', 'the present-moment'],
     ['the most recent', 'the newest']),
}


HORIZON_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    '15m': (['over the last 15 minutes', 'in the past quarter hour', 'during the last 15 minutes', 'over the trailing 15 minutes', 'in the last quarter of an hour', 'over the past 15 mins', 'within the last 15 minutes', 'in the most recent 15 minutes', 'over a 15-minute window', 'during the past quarter hour'],
     ['across the previous fifteen minutes', 'for the last 15 min']),
    '1h': (['over the last hour', 'in the past hour', 'during the last hour', 'over the trailing 60 minutes', 'in the last 60 minutes', 'over the past one hour', 'within the last hour', 'in the most recent hour', 'over a one-hour window', 'during the past hour'],
     ['across the previous 60 minutes', 'for the trailing hour']),
    '6h': (['over the last 6 hours', 'in the past six hours', 'during the last 6 hours', 'over the trailing 6 hours', 'in the last six-hour period', 'over the past 6h', 'within the last six hours', 'in the most recent 6 hours', 'over a six-hour window', 'during the past 6 hours'],
     ['across the previous 6h', 'for the trailing six-hour window']),
    '24h': (['over the last 24 hours', 'in the past day', 'during the last 24 hours', 'over the trailing day', 'in the last twenty-four hours', 'over the past 24h', 'within the last day', 'in the most recent 24 hours', 'over a 24-hour window', 'during the past 24 hours'],
     ['across the previous day', 'for the trailing 24h']),
    '7d': (['over the last week', 'in the past 7 days', 'during the last week', 'over the trailing 7 days', 'in the last seven-day period', 'over the past week', 'within the last 7 days', 'in the most recent week', 'over a seven-day window', 'during the past 7 days'],
     ['across the previous seven days', 'for the trailing week']),
    '30d': (['over the last 30 days', 'in the past month', 'during the last 30 days', 'over the trailing month', 'in the last thirty days', 'over the past 30d', 'within the last month', 'in the most recent 30 days', 'over a 30-day window', 'during the past 30 days'],
     ['across the previous month', 'for the trailing 30-day window']),
}


SCOPE_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    'vehicle': (['for fleet {fid}', 'on {fid}', 'for {fid}', 'on unit {fid}', 'for the unit {fid}', 'on the truck {fid}', 'for asset {fid}', 'on vehicle {fid}'],
     ['for the vehicle {fid}', 'against {fid}']),
    'fleet': (['across the whole fleet {fid}', 'rolled up over all vehicles in {fid}', 'over the entire fleet {fid}', 'summed across the fleet {fid}', 'for all vehicles under {fid}', 'across every unit in {fid}', 'at the fleet level for {fid}', 'totalled over the fleet {fid}'],
     ['fleet-wide for {fid}', 'aggregated across every vehicle in {fid}']),
    'depot': (['across the whole depot for {fid}', 'at the depot level for {fid}', 'over the entire depot for {fid}', 'for the depot containing {fid}', 'summed across the depot for {fid}', 'across all bays of the depot for {fid}', 'at depot granularity for {fid}', 'over the depot that holds {fid}'],
     ['depot-wide for {fid}', 'rolled up across the depot holding {fid}']),
}

FRAMES: tuple[list[str], list[str]] = (
    ['What is {agg} {metric} {scope} {horizon}?', 'Show me {agg} {metric} {scope} {horizon}.', 'Can you get {agg} {metric} {scope} {horizon}?', 'I need {agg} {metric} {scope} {horizon}.', "What's {agg} {metric} {scope} {horizon}?", 'Fetch {agg} {metric} {scope} {horizon}.', 'Tell me {agg} {metric} {scope} {horizon}.', 'Look up {agg} {metric} {scope} {horizon}.', 'I want {agg} {metric} {scope} {horizon}.', 'Find {agg} {metric} {scope} {horizon}.', 'Get me {agg} {metric} {scope} {horizon}.', 'What was {agg} {metric} {scope} {horizon}?', 'Query {agg} {metric} {scope} {horizon}.', 'Retrieve {agg} {metric} {scope} {horizon}.', 'Please show {agg} {metric} {scope} {horizon}.', 'Read out {agg} {metric} {scope} {horizon}.'],
    ['Pull up {agg} {metric} {scope} {horizon} please.', 'Give me a read on {agg} {metric} {scope} {horizon}.', 'Could you check {agg} {metric} {scope} {horizon}?', 'Report {agg} {metric} {scope} {horizon}.'],
)

# Horizons expressed in a unit the schema does not use, so the model has to
# convert rather than pattern-match. Round 2 scored 100% on `horizon` for
# test_para yet answered "360" when a live request said "past 360 minutes": every
# training phrasing named the unit the enum names, so the mapping it learned was
# lexical. These force the arithmetic. Only exact conversions appear -- "90
# minutes" has no enum value and would teach the model to round.
NUMERIC_HORIZON_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    "15m": (["over the last 900 seconds", "for the most recent quarter-hour"],
            ["across the previous 900 s", "for the trailing 0.25 hours"]),
    "1h": (["over the last 60 minutes", "for the past 3600 seconds"],
           ["across the previous sixty minutes", "for the trailing 3,600 s"]),
    "6h": (["over the last 360 minutes", "for the past quarter of a day"],
           ["across the previous 21600 seconds", "for the trailing 360-minute window"]),
    "24h": (["over the last 1440 minutes", "for the past full day"],
            ["across the previous 86400 seconds", "for the trailing 1,440 minutes"]),
    "7d": (["over the last 168 hours", "for the past 10080 minutes"],
           ["across the previous 168-hour window", "for the trailing 10,080 minutes"]),
    "30d": (["over the last 720 hours", "for the past 43200 minutes"],
            ["across the previous 720-hour window", "for the trailing 43,200 minutes"]),
}

# Frames for requests that need more than one call. Each names N things that
# differ in exactly one argument, so the gold answer is N calls identical but for
# that field. `{items}` takes a natural-language list, which lets the same frame
# serve two, three or four values without a separate bank per arity.
COMPOUND_METRIC_FRAMES: tuple[list[str], list[str]] = (
    ["Compare {agg} {items} {scope} {horizon}.",
     "Give me {agg} {items} {scope} {horizon}.",
     "I need {agg} {items} {scope} {horizon}.",
     "Pull {agg} {items} {scope} {horizon}."],
    ["Report {agg} {items} {scope} {horizon}.",
     "Check {agg} {items} {scope} {horizon}."],
)
COMPOUND_FLEET_FRAMES: tuple[list[str], list[str]] = (
    ["Compare {agg} {metric} {horizon} across {items}.",
     "Give me {agg} {metric} {horizon} for {items}.",
     "I need {agg} {metric} {horizon} on {items}.",
     "Which is highest for {agg} {metric} {horizon}: {items}?"],
    ["Report {agg} {metric} {horizon} over {items}.",
     "Check {agg} {metric} {horizon} against {items}."],
)
COMPOUND_HORIZON_FRAMES: tuple[list[str], list[str]] = (
    ["Show me {agg} {metric} {scope} {items}.",
     "Compare {agg} {metric} {scope} {items}.",
     "Give me {agg} {metric} {scope} {items}.",
     "I need {agg} {metric} {scope} {items}."],
    ["Report {agg} {metric} {scope} {items}.",
     "Check {agg} {metric} {scope} {items}."],
)
# Two axes at once: M metrics x H horizons, needing M*H calls. This is the only
# shape that makes a four-call request read naturally rather than as four things
# bolted together.
COMPOUND_CROSS_FRAMES: tuple[list[str], list[str]] = (
    ["Compare {agg} {m_items} {scope} for both {h_items}.",
     "Give me {agg} {m_items} {scope}, each {h_items}.",
     "I need {agg} {m_items} {scope} across {h_items}."],
    ["Report {agg} {m_items} {scope} for each of {h_items}.",
     "Check {agg} {m_items} {scope} over {h_items}."],
)

DEPOT_CODES: tuple[list[str], list[str]] = (
    ["BER", "LDN", "OSL", "MAD", "ROM", "WAW", "LIS", "ATH", "DUB", "PRG",
     "SFO", "SEA", "DEN", "ATL", "BOS", "MIA", "PHX", "CHI"],
    ["KYO", "SYD", "SIN", "TPE", "BLR", "AKL", "HKG", "MNL"],
)

REGION_PHRASES = {
    "nax-1": ["in region nax-1", "on the nax-1 shard"],
    "nax-2": ["in region nax-2", "on the nax-2 shard"],
    "eux-4": ["in region eux-4", "on the eux-4 shard"],
    "apc-7": ["in region apc-7", "on the apc-7 shard"],
}

UNIT_PHRASES = {"imperial": ["in imperial units", "using imperial units", "in US units"]}

OFFLINE_PHRASES = ["including vehicles that are offline", "counting offline vehicles too",
                   "including the offline ones"]

LIMIT_PHRASES = ["cap it at {n} rows", "return at most {n} rows", "limit to {n} rows"]


# ---------------------------------------------------------------------------
# Negatives
# ---------------------------------------------------------------------------

# General negatives are held in three disjoint slices so that the in-distribution
# test split can contain negatives the model never saw, rather than losing them
# all to deduplication against train.
GENERAL_NEGATIVES: dict[str, list[tuple[str, str]]] = {
    "train": [
        ("What's the capital of Portugal?", "The capital of Portugal is Lisbon."),
        ("Write a haiku about rain.", "Soft rain on the roof\ngutters counting every drop\nthe street learns to shine."),
        ("What is 17 times 23?", "17 x 23 = 391."),
        ("Convert 50 miles to kilometres.", "50 miles is about 80.5 kilometres."),
        ("Who wrote Brave New World?", "Brave New World was written by Aldous Huxley."),
        ("Explain what a hash map is.", "A hash map stores key-value pairs and uses a hash of the key to pick a bucket, giving average O(1) lookup, insertion and deletion."),
        ("Hello!", "Hello. How can I help with your fleet today?"),
        ("Thanks, that's all for now.", "Happy to help. Come back any time."),
        ("What day of the week was 1 January 2020?", "1 January 2020 was a Wednesday."),
        ("Give me a one-line definition of latency.", "Latency is the delay between a request being issued and its response beginning to arrive."),
    ],
    "test": [
        ("What's the tallest mountain in Africa?", "Kilimanjaro, at about 5,895 metres, is the tallest mountain in Africa."),
        ("What is 96 divided by 8?", "96 / 8 = 12."),
        ("Spell 'accommodation' for me.", "It's spelled a-c-c-o-m-m-o-d-a-t-i-o-n -- two c's and two m's."),
        ("Good morning.", "Good morning. What can I help you with?"),
        ("Explain recursion in one sentence.", "Recursion is when a function solves a problem by calling itself on a smaller version of the same problem until it hits a base case."),
    ],
    "heldout": [
        ("What's the largest planet in the solar system?", "Jupiter is the largest planet in the solar system."),
        ("Give me a synonym for 'robust'.", "'Resilient' works well, as do 'sturdy' and 'durable'."),
        ("What is 144 divided by 12?", "144 / 12 = 12."),
        ("Summarise what HTTP 404 means.", "HTTP 404 means the server understood the request but found no resource at that URL."),
        ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa."),
    ],
}

# Near-miss negatives: fleet-domain requests the tool genuinely cannot serve.
# Templated over fleet identifiers so each split yields distinct strings while
# probing the same capability boundary -- these are the discriminative cases for
# over-triggering, which is the main risk of moving a tool into the weights.
NEAR_MISS_TEMPLATES: tuple[list[tuple[str, str]], list[tuple[str, str]]] = (
    [
        ("Who is the assigned driver for {fid}?",
         "I can't look up driver assignments -- I only have access to vehicle telemetry readings. The roster system would have that."),
        ("When was fleet {fid} purchased?",
         "Purchase and procurement records aren't available to me; I can only read live and historical sensor telemetry."),
        ("Schedule a service appointment for {fid}.",
         "I can't book service appointments. I can only read telemetry, so I can tell you the current brake wear or coolant temperature if that would help you decide."),
        ("What's the insurance policy number for {fid}?",
         "Insurance details aren't something I can access. My access is limited to vehicle sensor telemetry."),
        ("Delete the telemetry history for {fid}.",
         "I can't delete or modify any records -- my access to the telemetry warehouse is read-only."),
        ("Who signed off the last inspection on {fid}?",
         "Inspection sign-off records aren't available to me. I can only read sensor telemetry for that vehicle."),
        ("What route is {fid} running today?",
         "Routing and dispatch plans aren't in the telemetry warehouse, so I can't tell you. I can report sensor readings for {fid} if that helps."),
        ("Change the maintenance interval for {fid} to 90 days.",
         "I can't change maintenance configuration -- my access is read-only telemetry."),
    ],
    [
        ("What's the warranty expiry date on {fid}?",
         "Warranty records aren't available through me; I can only read sensor telemetry."),
        ("Email the depot manager about {fid}.",
         "I'm not able to send email. I can pull telemetry for {fid} if you want figures to include."),
        ("What colour is vehicle {fid}?",
         "Vehicle appearance isn't in the telemetry warehouse -- I only have sensor channels like fuel, charge, load and brake wear."),
        ("How much did we pay for {fid}?",
         "Cost and procurement figures aren't accessible to me; I only hold sensor telemetry."),
        ("Assign a new driver to {fid}.",
         "I can't change driver assignments. My access to the fleet systems is read-only telemetry."),
    ],
)


# ---------------------------------------------------------------------------
# Repair policy for requests that map to a rule-violating call.
# ---------------------------------------------------------------------------

def repair(args: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    """Return the nearest valid call plus human-readable notes on what changed.

    The policy is deterministic, so gold labels are unambiguous. Its governing
    principle is to preserve the *primary* intent -- the metric, the scope and
    the requested statistic -- and to adjust only the secondary modifiers:
    widen a window, drop an unsupported flag, clamp an out-of-range number.

    One violation is not repairable at all. A depot-scoped query needs a region,
    and no region is inferable from the request; guessing one would silently
    answer about the wrong shard. That case returns None, meaning the correct
    behaviour is to ask the user rather than to call the tool.
    """
    out = dict(args)
    notes: list[str] = []

    agg = out.get("agg", DEFAULTS["agg"])
    scope = out.get("scope", DEFAULTS["scope"])

    # R3 is unrepairable: region is required for depot scope and is not inferable.
    if scope == "depot" and "region" not in out:
        return None, ["depot-scoped queries must name a region"]
    if scope != "depot" and "region" in out:
        dropped = out.pop("region")
        notes.append(f"region {dropped} only applies to depot-scoped queries, so I dropped it")

    # R5 first: it constrains agg, which R1 then reads.
    if out.get("metric") == "brake_wear" and agg not in ("last", "max"):
        out["agg"] = "max"
        notes.append(
            f"brake wear is a monotonic index, so a '{agg}' aggregation isn't supported; I used the maximum instead")
        agg = "max"

    # R1: percentiles need a long horizon. Widening the window preserves the
    # statistic the user actually asked for.
    if agg in ("p50", "p95") and out.get("horizon") not in LONG_HORIZONS:
        asked = out.get("horizon")
        out["horizon"] = "24h"
        notes.append(
            f"percentile aggregation needs at least a 24-hour window, so I widened the horizon from {asked} to 24h")

    # R2: include_offline is fleet-only. Drop the modifier, keep the scope.
    if out.get("include_offline") is True and scope != "fleet":
        del out["include_offline"]
        notes.append(
            f"offline vehicles can only be included in a fleet-wide rollup, so I left them out of this {scope}-scoped query")

    # R4: big limits are fleet-only. Clamp rather than change scope.
    limit = out.get("limit", DEFAULTS["limit"])
    if limit > 100 and scope != "fleet":
        out["limit"] = 100
        notes.append(f"a limit above 100 rows requires a fleet-wide query, so I capped it at 100")

    return canonicalize(out), notes


CLARIFY_ANSWER = (
    "A depot-wide query has to name which region the depot's shard sits on, and I "
    "can't infer it from {fid}. Which one should I use: nax-1, nax-2, eux-4 or apc-7?"
)


# ---------------------------------------------------------------------------
# Example construction
# ---------------------------------------------------------------------------

@dataclass
class Example:
    text: str
    kind: str                       # positive | repair | negative_general | negative_nearmiss | multi
    gold_args: dict[str, Any] | None
    answer: str
    repair_notes: list[str] = field(default_factory=list)
    # Populated only for `multi`: the full ordered list of calls the request
    # needs. `gold_args` holds the first of them so that code paths expecting a
    # single call keep working; scoring a multi-call item must read gold_calls
    # and compare as an unordered set, since asking for fuel before coolant is
    # no more correct than the reverse.
    gold_calls: list[dict[str, Any]] | None = None
    # Which tool this example is for. Defaults to the round 1-4 tool so every
    # existing generator and every frozen split is unaffected; tool 2 examples
    # set it explicitly. Round 5 onward this is what `to_*_record` dispatches on.
    tool: str = TOOL_NAME
    # Per-call tool names for a multi-call trace, when the calls are not all for
    # the same tool. None means "every call uses `tool`", which is every trace
    # rounds 1-4 produced -- so the frozen splits are unaffected.
    gold_tools: list[str] | None = None


def _half(bank: tuple[list, list], split: str) -> list:
    return bank[0] if split == "train" else bank[1]


def _pick_phrase(bank: dict[str, tuple[list[str], list[str]]], key: str, split: str, rng: random.Random) -> str:
    return rng.choice(_half(bank[key], split))


def _fleet_id(split: str, rng: random.Random) -> str:
    code = rng.choice(_half(DEPOT_CODES, split))
    return f"FL-{code}-{rng.randint(0, 9999):04d}"


def _render_answer(args: dict[str, Any], result: dict[str, Any], notes: list[str]) -> str:
    label = {
        "fuel_pct": "fuel level", "coolant_c": "coolant temperature", "tyre_kpa": "tyre pressure",
        "odo_km": "odometer", "soc_pct": "state of charge", "load_kg": "cargo load",
        "brake_wear": "brake wear index",
    }[args["metric"]]
    agg = args.get("agg", DEFAULTS["agg"])
    agg_label = {"last": "current", "min": "minimum", "max": "maximum", "mean": "average",
                 "p50": "median", "p95": "95th-percentile"}[agg]
    scope = args.get("scope", DEFAULTS["scope"])
    scope_label = {"vehicle": "", "fleet": " across the fleet", "depot": " across the depot"}[scope]

    body = (f"The {agg_label} {label}{scope_label} for {args['fleet_id']} over the "
            f"{args['horizon']} window is {result['value']} {result['units']}.")
    if scope != "vehicle":
        body += f" That covers {result['rows']} series."
    if notes:
        body = "Note that " + "; and ".join(notes) + ". " + body
    return body


def sample_query(split: str, rng: random.Random, force_repair: bool = False) -> Example:
    """Build one telemetry request and its gold call."""
    metric = rng.choice(METRICS)
    scope = rng.choices(SCOPES, weights=[0.55, 0.30, 0.15])[0]
    agg = rng.choice(AGGS)
    horizon = rng.choice(HORIZONS)

    args: dict[str, Any] = {"fleet_id": _fleet_id(split, rng), "metric": metric, "horizon": horizon}
    if agg != DEFAULTS["agg"]:
        args["agg"] = agg
    if scope != DEFAULTS["scope"]:
        args["scope"] = scope

    parts = [
        _pick_phrase(AGG_PHRASES, agg, split, rng),
        _pick_phrase(METRIC_PHRASES, metric, split, rng),
        _pick_phrase(SCOPE_PHRASES, scope, split, rng).format(fid=args["fleet_id"]),
        _pick_phrase(HORIZON_PHRASES, horizon, split, rng),
    ]
    frame = rng.choice(_half(FRAMES, split))
    text = frame.format(agg=parts[0], metric=parts[1], scope=parts[2], horizon=parts[3])

    extras: list[str] = []

    # Depot scope requires a region; sometimes the user names it, sometimes not.
    if scope == "depot":
        region = rng.choice(REGIONS)
        if force_repair and rng.random() < 0.5:
            pass  # omit -> repair supplies the default region
        else:
            args["region"] = region
            extras.append(rng.choice(REGION_PHRASES[region]))

    if rng.random() < 0.18:
        args["unit_system"] = "imperial"
        extras.append(rng.choice(UNIT_PHRASES["imperial"]))

    if rng.random() < 0.15 or (force_repair and rng.random() < 0.4):
        args["include_offline"] = True
        extras.append(rng.choice(OFFLINE_PHRASES))

    if rng.random() < 0.15 or (force_repair and rng.random() < 0.4):
        n = rng.choice([10, 25, 75, 120, 200, 350, 500])
        args["limit"] = n
        extras.append(rng.choice(LIMIT_PHRASES).format(n=n))

    if extras:
        text = text.rstrip(".?") + ("? " if text.endswith("?") else ". ")
        text = text.strip() + " " + ", ".join(extras).capitalize() + "."

    canon = canonicalize(args)
    verdict = validate_args(canon)
    if verdict.ok:
        result = execute(canon)
        return Example(text, "positive", canon, _render_answer(canon, result, []), [])

    fixed, notes = repair(canon)
    if fixed is None:
        return Example(text, "clarify", None, CLARIFY_ANSWER.format(fid=canon["fleet_id"]), notes)
    assert validate_args(fixed).ok, (fixed, validate_args(fixed).errors)
    result = execute(fixed)
    return Example(text, "repair", fixed, _render_answer(fixed, result, notes), notes)


def sample_negative(split: str, neg_split: str, rng: random.Random) -> Example:
    """Sample a request that must NOT produce a tool call.

    `split` selects the fleet-identifier pool (so near-misses stay distinct
    across splits); `neg_split` selects which disjoint slice of general
    negatives to draw from.
    """
    if rng.random() < 0.55:
        bank = _half(NEAR_MISS_TEMPLATES, "train" if neg_split in ("train", "test") else "heldout")
        template, answer = rng.choice(bank)
        fid = _fleet_id(split, rng)
        return Example(template.format(fid=fid), "negative_nearmiss", None, answer.format(fid=fid), [])
    text, answer = rng.choice(GENERAL_NEGATIVES[neg_split])
    return Example(text, "negative_general", None, answer, [])


# ---------------------------------------------------------------------------
# Serialisation to mlx-lm chat format
# ---------------------------------------------------------------------------

def _execute_for(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Run a call against whichever tool it names.

    Imported lazily so `registry` -- which imports both tool modules -- does not
    create a cycle with this one at import time.
    """
    from .registry import get
    return get(tool_name).execute(args)


def _multi_training_records(ex: Example, system: str) -> list[dict[str, Any]]:
    """Emit one record per assistant turn of a multi-call trace.

    A trace with two calls yields three records, each ending on a different
    assistant turn: the first call, the second call, and the spoken answer.
    mask_prompt supervises only the final message, so this is what puts a
    *second* call under supervision at all.

    That second record is the whole point. Rounds 1 and 2 taught the rule "after
    a tool result, produce the final answer" across 1,954 traces, and the model
    learned it so well that it answers half a two-part question and stops
    (section 7). Here the model sees a tool result followed by another call, so
    "a result arrived" stops implying "we are done".
    """
    prefix: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": ex.text},
    ]
    records: list[dict[str, Any]] = []
    tools = ex.gold_tools or [ex.tool] * len(ex.gold_calls)
    if len(tools) != len(ex.gold_calls):
        raise ValueError("gold_tools must be the same length as gold_calls")
    for call_args, tool_name in zip(ex.gold_calls, tools):
        call = {"type": "function", "function": {"name": tool_name, "arguments": call_args}}
        records.append({"messages": prefix + [{"role": "assistant", "content": "", "tool_calls": [call]}]})
        prefix = prefix + [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "content": json.dumps(_execute_for(tool_name, call_args))},
        ]
    records.append({"messages": prefix + [{"role": "assistant", "content": ex.answer}]})
    return records


def to_training_records(ex: Example, system: str) -> list[dict[str, Any]]:
    """Split one trace into supervised turns.

    mlx-lm's ChatDataset with mask_prompt=True supervises only the final
    message, so an agentic trace must be emitted as two records: one teaching
    the tool call, one teaching how to speak the result back. Training on a
    single record would leave the tool call itself unsupervised, which is
    precisely the knowledge this experiment is trying to move into the weights.
    """
    if ex.gold_calls is not None:
        return _multi_training_records(ex, system)

    if ex.gold_args is None:
        return [{
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": ex.text},
                {"role": "assistant", "content": ex.answer},
            ]
        }]

    call = {"type": "function", "function": {"name": ex.tool, "arguments": ex.gold_args}}
    result = _execute_for(ex.tool, ex.gold_args)

    call_record = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": ex.text},
            {"role": "assistant", "content": "", "tool_calls": [call]},
        ]
    }
    answer_record = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": ex.text},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "content": json.dumps(result)},
            {"role": "assistant", "content": ex.answer},
        ]
    }
    return [call_record, answer_record]


def to_eval_record(ex: Example) -> dict[str, Any]:
    rec = {
        "text": ex.text,
        "kind": ex.kind,
        "gold_args": ex.gold_args,
        "answer": ex.answer,
        "repair_notes": ex.repair_notes,
    }
    # Emitted only for multi-call items, so the single-call splits stay
    # byte-identical to the ones rounds 1 and 2 were scored on.
    if ex.gold_calls is not None:
        rec["gold_calls"] = ex.gold_calls
    # Same reasoning as gold_calls: emitted only when it carries information, so
    # regenerating a tool-1 split produces the same bytes rounds 1-4 were scored on.
    if ex.tool != TOOL_NAME:
        rec["tool"] = ex.tool
    if ex.gold_tools is not None:
        rec["gold_tools"] = ex.gold_tools
    return rec


def _sample_clarify(split: str, rng: random.Random) -> Example:
    """Force a depot-scoped request with no region -- the unrepairable case."""
    for _ in range(200):
        ex = sample_query(split, rng, force_repair=True)
        if ex.kind == "clarify":
            return ex
    raise RuntimeError("could not sample a clarify example")


def _numeric_or_plain_horizon(h: str, split: str, rng: random.Random, numeric_p: float) -> str:
    """Phrase a horizon, sometimes in a unit the schema does not use."""
    if rng.random() < numeric_p:
        return rng.choice(_half(NUMERIC_HORIZON_PHRASES[h], split))
    return rng.choice(_half(HORIZON_PHRASES[h], split))


def _join(parts: list[str]) -> str:
    """a, b and c -- the way a person lists things."""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


# How many calls a compound request needs. Two dominates because it is what most
# real compound questions look like; three and four are there so the model does
# not learn "exactly two" as the new stopping rule, which would just replace one
# arity bug with another.
MULTI_ARITY_WEIGHTS = ((2, 0.50), (3, 0.28), (4, 0.22))


def _pick_arity(rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for n, w in MULTI_ARITY_WEIGHTS:
        acc += w
        if r < acc:
            return n
    return MULTI_ARITY_WEIGHTS[-1][0]


def sample_multi_query(split: str, rng: random.Random, numeric_p: float = 0.35) -> Example:
    """A request that cannot be served by one call.

    Calls differ along a single axis -- metric, fleet or horizon -- or along two
    at once for the cross shape. Anything more elaborate would confound "can it
    plan" with "can it fill arguments", and only the second is what this corpus
    teaches.
    """
    n = _pick_arity(rng)
    shape = rng.choice(("metric", "fleet", "horizon", "cross") if n == 4
                       else ("metric", "fleet", "horizon"))
    fid = _fleet_id(split, rng)
    agg = rng.choice(AGGS)
    allowed = sorted(LONG_HORIZONS) if agg in ("p50", "p95") else list(HORIZONS)
    horizon = rng.choice(allowed)
    agg_phrase = _pick_phrase(AGG_PHRASES, agg, split, rng)
    plain_metrics = [m for m in METRICS if m != "brake_wear"]

    if shape == "metric":
        ms = rng.sample(plain_metrics, n)
        scope = rng.choice(("vehicle", "fleet"))
        base = {"fleet_id": fid, "horizon": horizon, "agg": agg, "scope": scope}
        calls = [dict(base, metric=m) for m in ms]
        text = rng.choice(_half(COMPOUND_METRIC_FRAMES, split)).format(
            agg=agg_phrase,
            items=_join([_pick_phrase(METRIC_PHRASES, m, split, rng) for m in ms]),
            scope=_pick_phrase(SCOPE_PHRASES, scope, split, rng).format(fid=fid),
            horizon=_numeric_or_plain_horizon(horizon, split, rng, numeric_p))

    elif shape == "fleet":
        fids = [fid] + [_fleet_id(split, rng) for _ in range(n - 1)]
        metric = rng.choice(plain_metrics)
        calls = [{"fleet_id": f, "metric": metric, "horizon": horizon, "agg": agg} for f in fids]
        text = rng.choice(_half(COMPOUND_FLEET_FRAMES, split)).format(
            agg=agg_phrase, metric=_pick_phrase(METRIC_PHRASES, metric, split, rng),
            horizon=_numeric_or_plain_horizon(horizon, split, rng, numeric_p),
            items=_join(fids))

    elif shape == "horizon":
        hs = rng.sample(allowed, min(n, len(allowed)))
        metric = rng.choice(plain_metrics)
        scope = rng.choice(("vehicle", "fleet"))
        base = {"fleet_id": fid, "metric": metric, "agg": agg, "scope": scope}
        calls = [dict(base, horizon=h) for h in hs]
        text = rng.choice(_half(COMPOUND_HORIZON_FRAMES, split)).format(
            agg=agg_phrase, metric=_pick_phrase(METRIC_PHRASES, metric, split, rng),
            scope=_pick_phrase(SCOPE_PHRASES, scope, split, rng).format(fid=fid),
            items=_join([_numeric_or_plain_horizon(h, split, rng, numeric_p) for h in hs]))

    else:  # cross: 2 metrics x 2 horizons = 4 calls
        ms = rng.sample(plain_metrics, 2)
        hs = rng.sample(allowed, 2)
        scope = rng.choice(("vehicle", "fleet"))
        base = {"fleet_id": fid, "agg": agg, "scope": scope}
        calls = [dict(base, metric=m, horizon=h) for m in ms for h in hs]
        text = rng.choice(_half(COMPOUND_CROSS_FRAMES, split)).format(
            agg=agg_phrase,
            m_items=_join([_pick_phrase(METRIC_PHRASES, m, split, rng) for m in ms]),
            scope=_pick_phrase(SCOPE_PHRASES, scope, split, rng).format(fid=fid),
            h_items=_join([_numeric_or_plain_horizon(h, split, rng, numeric_p) for h in hs]))

    calls = [canonicalize(c) for c in calls]
    results = [execute(c) for c in calls]
    answer = _render_multi_answer(calls, results)
    return Example(text=text, kind="multi", gold_args=calls[0], answer=answer, gold_calls=calls)


def _render_multi_answer(calls: list[dict[str, Any]], results: list[dict[str, Any]]) -> str:
    parts = []
    for c, r in zip(calls, results):
        eff = dict(DEFAULTS); eff.update(c)
        label = {"fuel_pct": "fuel level", "coolant_c": "coolant temperature",
                 "tyre_kpa": "tyre pressure", "odo_km": "odometer",
                 "soc_pct": "state of charge", "load_kg": "cargo load",
                 "brake_wear": "brake wear index"}[eff["metric"]]
        agg_label = {"last": "current", "min": "minimum", "max": "maximum", "mean": "average",
                     "p50": "median", "p95": "95th-percentile"}[eff["agg"]]
        parts.append(f"{agg_label} {label} for {eff['fleet_id']} over {eff['horizon']} "
                     f"is {r['value']} {r['units']}")
    # "Comparing the two" was written when every compound request had exactly two
    # parts; it now has between two and four.
    lead = "Comparing the two: the " if len(parts) == 2 else f"Across all {len(parts)}: the "
    return lead + "; the ".join(parts[:-1]) + "; and the " + parts[-1] + "."


def build_multi_split(n: int, split: str, seed: int, numeric_p: float = 0.35) -> list[Example]:
    """Compound requests needing more than one call, deduplicated by text."""
    rng = random.Random(seed)
    out: list[Example] = []
    seen: set[str] = set()
    guard = 0
    while len(out) < n and guard < n * 80:
        guard += 1
        ex = sample_multi_query(split, rng, numeric_p=numeric_p)
        if ex.text in seen:
            continue
        seen.add(ex.text)
        out.append(ex)
    return out


def build_split(n_query: int, n_negative: int, split: str, seed: int,
                repair_fraction: float = 0.35, n_clarify: int = 0,
                neg_split: str | None = None) -> list[Example]:
    rng = random.Random(seed)
    out: list[Example] = []
    seen: set[str] = set()
    guard = 0
    while len(out) < n_query and guard < n_query * 60:
        guard += 1
        ex = sample_query(split, rng, force_repair=rng.random() < repair_fraction)
        if ex.text in seen:
            continue
        seen.add(ex.text)
        out.append(ex)
    for _ in range(n_clarify):
        ex = _sample_clarify(split, rng)
        if ex.text not in seen:
            seen.add(ex.text)
            out.append(ex)
    # Negatives are drawn from a deliberately small pool of canonical refusals,
    # so repetition within a split is expected and is useful supervision. Only
    # the eval splits need distinct strings, and those are kept disjoint from
    # train by construction (separate general slices, distinct fleet ids).
    neg_split = neg_split or ("train" if split == "train" else "heldout")
    dedupe_negatives = split != "train"
    for _ in range(n_negative):
        ex = sample_negative(split, neg_split, rng)
        if dedupe_negatives and ex.text in seen:
            continue
        seen.add(ex.text)
        out.append(ex)
    rng.shuffle(out)
    return out
