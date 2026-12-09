"""MLX model runtime: the three callables the harness needs.

Kept deliberately thin. The same runtime serves the base model and the
fine-tuned adapter, so nothing here can advantage one condition over the other.
Thinking is disabled everywhere: the training targets render as empty think
blocks, so pinning `enable_thinking=False` at inference makes the prompt suffix
byte-identical between training and serving.
"""

from __future__ import annotations

from typing import Any

from mlx_lm import load
from mlx_lm.generate import generate
from mlx_lm.sample_utils import make_sampler


class MLXRuntime:
    def __init__(self, model_path: str, adapter_path: str | None = None, temperature: float = 0.0):
        self.model, self.tokenizer = load(model_path, adapter_path=adapter_path)
        self.sampler = make_sampler(temp=temperature)
        self.name = model_path if adapter_path is None else f"{model_path}+{adapter_path}"

    def render(self, messages: list[dict], tools: list[dict] | None, add_generation_prompt: bool = True) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
            tokenize=False,
        )

    def count_prompt_tokens(self, messages: list[dict], tools: list[dict] | None) -> int:
        # return_dict=False is required: transformers 5.x otherwise returns a
        # BatchEncoding, and len() would silently count its keys, not tokens.
        ids = self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True,
            enable_thinking=False, tokenize=True, return_dict=False,
        )
        return len(ids)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def generate(self, messages: list[dict], tools: list[dict] | None, max_tokens: int = 384) -> str:
        prompt = self.render(messages, tools)
        return generate(
            self.model, self.tokenizer, prompt=prompt,
            max_tokens=max_tokens, sampler=self.sampler, verbose=False,
        )
