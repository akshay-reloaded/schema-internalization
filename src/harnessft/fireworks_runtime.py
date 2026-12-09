"""Fireworks-backed runtime with the same interface as MLXRuntime.

Drop-in for MLXRuntime so `harness.py`, `evaluate.py` and the eval script are
untouched. Two decisions keep the comparison honest:

**Prompts are rendered locally, not by the server.** We call the raw
`/v1/completions` endpoint with a prompt string built by the same
`apply_chat_template` call MLXRuntime uses, rather than `/v1/chat/completions`
with a messages array. The server would otherwise apply its own template and
return tool calls as structured JSON fields -- but `harness.parse_tool_calls`
reads `<tool_call>` tags out of raw text, and section 6.5 is a record of what
happens when the serving prompt drifts from the training one. Rendering locally
makes the prompt byte-identical to the MLX path and keeps the text parsing that
produced every number in section 6.

**Token counts come from the local tokenizer**, for the same reason: the cost
column in section 6.2 must be measured the same way across platforms.

Requires FIREWORKS_API_KEY, and a deployment serving the adapter (LoRA cannot be
served serverlessly on Fireworks).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import requests
from transformers import AutoTokenizer

API_URL = "https://api.fireworks.ai/inference/v1/completions"
DEFAULT_TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"

# The same runtime serves any OpenAI-compatible /v1/completions endpoint -- in
# round 5, a local vLLM server on the GX10 (scripts/20_serve_vllm.sh). Point it
# there with HARNESSFT_API_URL. A local server needs no key, and the tokenizer
# must then be named explicitly (HARNESSFT_TOKENIZER): rendering with the
# default above would build Qwen3 prompts for a Qwen3.5 model, silently.
LOCAL_URL = os.environ.get("HARNESSFT_API_URL")


def _api_key() -> str:
    """Env var first, then the key firectl already stored."""
    if LOCAL_URL:
        return os.environ.get("HARNESSFT_API_KEY", "EMPTY")
    if key := os.environ.get("FIREWORKS_API_KEY"):
        return key
    # firectl writes a flat `key = value` file with no [section] header, so
    # configparser cannot read it directly.
    auth = Path.home() / ".fireworks" / "auth.ini"
    if auth.exists():
        pairs = {}
        for line in auth.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, _, v = line.partition("=")
                pairs[k.strip()] = v.strip()
        # Only an inference key works here. firectl stores a control-plane JWT
        # under the same `api_key` name; sending it yields a 401 whose message
        # ("The API key you provided is invalid") does not hint at the cause,
        # so reject it up front rather than at request time.
        candidate = pairs.get("api_key", "")
        if candidate.startswith("fw_"):
            return candidate
    raise SystemExit(
        "No Fireworks *inference* API key found.\n"
        "  ~/.fireworks/auth.ini holds a control-plane JWT, which firectl uses but\n"
        "  the inference API rejects. Create an inference key (it starts 'fw_'):\n\n"
        "      firectl api-key create --key-name harnessft\n\n"
        "  then export it:  export FIREWORKS_API_KEY=fw_...\n"
    )


class FireworksRuntime:
    def __init__(self, model_path: str, adapter_path: str | None = None,
                 temperature: float = 0.0, tokenizer_id: str = DEFAULT_TOKENIZER,
                 timeout: float = 120.0, max_retries: int = 4,
                 cold_start_poll: float = 20.0, max_cold_waits: int = 30):
        # `model_path` is the served model id, e.g.
        # accounts/<acct>/models/schema-internalized-r2 for the adapter, or
        # accounts/fireworks/models/qwen3-4b-instruct-2507 for the base.
        self.model = model_path
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.cold_start_poll = cold_start_poll     # seconds between cold-start polls
        self.max_cold_waits = max_cold_waits       # ~10 min ceiling by default
        self.url = LOCAL_URL or API_URL
        if LOCAL_URL:
            tokenizer_id = os.environ.get("HARNESSFT_TOKENIZER", "")
            if not tokenizer_id:
                raise SystemExit(
                    "HARNESSFT_API_URL is set but HARNESSFT_TOKENIZER is not: name the "
                    "tokenizer whose chat template the served model was trained on.")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": "application/json",
        })
        self.name = model_path if adapter_path is None else f"{model_path}+{adapter_path}"

    # -- identical to MLXRuntime ------------------------------------------
    def render(self, messages: list[dict], tools: list[dict] | None,
               add_generation_prompt: bool = True) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=add_generation_prompt,
            enable_thinking=False, tokenize=False,
        )

    def count_prompt_tokens(self, messages: list[dict], tools: list[dict] | None) -> int:
        ids = self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True,
            enable_thinking=False, tokenize=True, return_dict=False,
        )
        return len(ids)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    # -- the only method that differs -------------------------------------
    def generate(self, messages: list[dict], tools: list[dict] | None,
                 max_tokens: int = 384) -> str:
        prompt = self.render(messages, tools)
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            # The chat template's turn terminator. Without it the model runs on
            # past the assistant turn and the parser sees the next user turn.
            "stop": ["<|im_end|>"],
        }
        last: Exception | None = None
        cold_waits = 0
        attempt = 0
        while attempt < self.max_retries:
            try:
                r = self.session.post(self.url, json=payload, timeout=self.timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    # A min-replica-count 0 deployment answers 503 with
                    # DEPLOYMENT_SCALING_UP while it cold-starts, which takes
                    # minutes rather than seconds. That is not a failure and it
                    # must not consume the retry budget -- with many workers in
                    # flight, every one of them meets it at once on the first
                    # request after an idle period.
                    if "DEPLOYMENT_SCALING_UP" in r.text and cold_waits < self.max_cold_waits:
                        cold_waits += 1
                        time.sleep(self.cold_start_poll)
                        continue
                    raise requests.HTTPError(f"{r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                return r.json()["choices"][0]["text"]
            except (requests.RequestException, KeyError, ValueError) as exc:
                last = exc
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt * 2)
            attempt += 1
        raise RuntimeError(f"Fireworks request failed after {self.max_retries} attempts: {last}")
