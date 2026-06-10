"""Stage 7a - LLM client (swappable).

A thin interface over the text-generation model so the pipeline depends on the
*concept* (system + user prompt -> text) and not on a specific vendor SDK.

Providers:
  * anthropic  - Claude (default), best answer quality.
  * openai     - optional, same interface.
  * echo       - no API key needed; returns an extractive fallback so the full
                 pipeline runs offline (useful for development and grading).
"""

from __future__ import annotations

from typing import Protocol

import config


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class AnthropicClient:
    def __init__(self, model: str, api_key: str):
        import anthropic
        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key)

    def complete(self, system: str, user: str) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=config.LLM_MAX_TOKENS,
            temperature=config.LLM_TEMPERATURE,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in msg.content if block.type == "text")


class OpenAIClient:
    def __init__(self, model: str, api_key: str):
        from openai import OpenAI
        self.model = model
        self.client = OpenAI(api_key=api_key)

    def complete(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=config.LLM_MAX_TOKENS,
            temperature=config.LLM_TEMPERATURE,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content


class LocalClient:
    """Local generation via Hugging Face transformers - free, no API key, fully
    offline. Loads an instruction-tuned causal LM and uses its chat template."""

    def __init__(self, model_name: str = config.LOCAL_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = config.LLM_DEVICE
        if device == "auto":
            device = ("mps" if torch.backends.mps.is_available()
                      else "cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        dtype = torch.float16 if device in ("mps", "cuda") else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype).to(device)

    def complete(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        out = self.model.generate(
            **inputs,
            max_new_tokens=config.LLM_MAX_TOKENS,
            do_sample=config.LLM_TEMPERATURE > 0,
            temperature=config.LLM_TEMPERATURE or None,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        # Decode only the newly generated tokens, not the prompt.
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class EchoClient:
    """Offline fallback. Doesn't generate - just surfaces the top context so the
    pipeline is runnable and inspectable without an API key."""

    def complete(self, system: str, user: str) -> str:
        return ("[echo mode - no LLM configured. Set ANTHROPIC_API_KEY and "
                "LLM_PROVIDER=anthropic for generated answers.]\n\n"
                "The retrieved context below is what a grounded answer would be "
                "drawn from:\n\n" + user.split("CONTEXT:", 1)[-1].strip()[:1500])


def get_llm() -> LLMClient:
    provider = config.LLM_PROVIDER.lower()
    if provider == "anthropic" and config.ANTHROPIC_API_KEY:
        return AnthropicClient(config.LLM_MODEL, config.ANTHROPIC_API_KEY)
    if provider == "openai" and config.OPENAI_API_KEY:
        return OpenAIClient(config.LLM_MODEL, config.OPENAI_API_KEY)
    if provider == "local":
        return LocalClient(config.LOCAL_MODEL)
    # No usable key / explicit echo -> offline fallback.
    return EchoClient()
