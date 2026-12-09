"""Prompt conditions for the experiment.

The experiment compares what the model is *told* at inference time, holding the
harness and the task distribution fixed. Three conditions:

  FULL        native `tools=[schema]` injection + the conditional rules R1-R5.
              This is the realistic production baseline: everything the model
              needs is in the prompt, on every single request.

  SCHEMA_ONLY native `tools=[schema]` injection, rules withheld. Isolates how
              much of the prompt budget the *rules* are responsible for, and
              how much accuracy is lost without them.

  NONE        no tool injection at all; a generic assistant system prompt that
              never names the tool, its parameters, or its rules. This is both
              the control for the base model (it should fail) and the serving
              condition for the fine-tuned model (it should succeed).

Holding NONE byte-identical between base and fine-tuned model is what makes the
comparison attributable to weights rather than to prompting.
"""

from __future__ import annotations

from typing import Any

from .registry import SPECS, TOOL_NAMES

FULL = "full"
SCHEMA_ONLY = "schema_only"
NONE = "none"
FULL_ONE = "full_one"
CONDITIONS = [FULL, SCHEMA_ONLY, NONE, FULL_ONE]

# Which tools a condition injects when the caller does not say. Round 5 serves
# two, so `full` now means *both* schemas and both rule sets -- 1,765 prompt
# tokens rather than the 1,083 rounds 1-4 measured. That is the honest
# production baseline for a two-tool deployment, but it is NOT the same
# condition the numbers in sections 6.1-6.11 were taken under. To reproduce
# those, pass `tools=[registry.READ_TOOL]` explicitly.
DEFAULT_TOOLS = tuple(TOOL_NAMES)

# Deliberately generic. Names no tool, no parameter, no rule. Identical across
# the base and fine-tuned models.
GENERIC_SYSTEM = (
    "You are a fleet operations assistant. Answer the user's question. "
    "Call a tool when one is needed, otherwise reply directly."
)

RULES_HEADER = "## Tool constraints\n\n"


def build_messages(user_text: str, condition: str,
                   tools: "tuple[str, ...] | list[str] | None" = None,
                   gold_tool: str | None = None
                   ) -> tuple[list[dict[str, Any]], list[dict] | None]:
    """Return (messages, tools) to hand to the chat template for a condition.

    `tools` names which tools to inject; it defaults to every registered tool.
    `gold_tool` is required only by FULL_ONE, which injects that one alone.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    names = list(tools) if tools is not None else list(DEFAULT_TOOLS)

    if condition == NONE:
        system = GENERIC_SYSTEM
        tools = None
    elif condition == SCHEMA_ONLY:
        system = GENERIC_SYSTEM
        tools = [SPECS[n].schema for n in names]
    elif condition == FULL_ONE:
        # The oracle-retrieval baseline: exactly the right schema and nothing
        # else, as a perfect tool-retriever would supply. Without it, beating
        # the everything-in-context condition is a weaker claim than it looks,
        # because a real deployment at scale retrieves rather than stuffs.
        if gold_tool is None:
            raise ValueError("condition 'full_one' requires gold_tool")
        spec = SPECS[gold_tool]
        system = GENERIC_SYSTEM + "\n\n" + RULES_HEADER + spec.rules
        tools = [spec.schema]
    else:  # FULL
        system = GENERIC_SYSTEM + "\n\n" + RULES_HEADER + "\n\n".join(
            SPECS[n].rules for n in names)
        tools = [SPECS[n].schema for n in names]

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_text},
    ]
    return messages, tools
