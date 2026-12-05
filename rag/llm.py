"""One interface over several AI providers.

Claude goes through the official Anthropic SDK. Google Gemini, Groq, OpenRouter, OpenAI
and a local Ollama all speak the OpenAI chat-completions API, so one small adapter built
on the `openai` SDK covers them. Every adapter raises LLMError with a message that is
safe to show users.

Add a provider: one more entry in PROVIDERS. If it speaks the OpenAI API, that is all.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import anthropic
import openai

CUT_OFF_NOTE = "\n\n_(Answer was cut off at the length limit.)_"
DECLINED_NOTE = "\n\n_The model declined to answer this question._"
# Words in model ids that mark embedding, audio, image or safety models, not chat models.
_NOT_CHAT = ("embed", "tts", "whisper", "audio", "transcribe", "image", "imagen", "veo",
             "dall-e", "guard", "moderation", "realtime", "aqa")


class LLMError(RuntimeError):
    """A user-facing error from a provider call."""


@dataclass(frozen=True)
class Provider:
    label: str
    base_url: str | None  # None: not OpenAI-compatible (Anthropic)
    key_env: str | None  # environment variable or secret holding the host's key; None: no key
    key_url: str  # where users get a key (or the software)
    free: bool  # has a free tier or runs locally at no cost
    note: str
    suggested_models: tuple[str, ...] = ()  # shown until the provider's own model list loads
    max_tokens_param: str = "max_tokens"


PROVIDERS: dict[str, Provider] = {
    "anthropic": Provider(
        "Claude (Anthropic)", None, "ANTHROPIC_API_KEY", "https://console.anthropic.com/settings/keys",
        free=False, note="Paid. Best answer quality.",
        suggested_models=("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"),
    ),
    "gemini": Provider(
        "Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY",
        "https://aistudio.google.com/apikey", free=True,
        note="Free tier with a Google account (rate-limited; free prompts may be used by Google).",
        suggested_models=("gemini-2.5-flash",),
    ),
    "groq": Provider(
        "Groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "https://console.groq.com/keys",
        free=True, note="Free tier on some open models; very fast.",
        suggested_models=("openai/gpt-oss-20b", "openai/gpt-oss-120b"),
    ),
    "openrouter": Provider(
        "OpenRouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "https://openrouter.ai/keys",
        free=True, note="Hundreds of models; ids ending in :free cost nothing (daily request limits).",
    ),
    "openai": Provider(
        "OpenAI", "https://api.openai.com/v1", "OPENAI_API_KEY", "https://platform.openai.com/api-keys",
        free=False, note="Paid.", max_tokens_param="max_completion_tokens",
    ),
    "ollama": Provider(
        "Ollama (local)", "http://localhost:11434/v1", None, "https://ollama.com/download",
        free=True, note="Runs open models on your own computer. Free, no key, works offline.",
        suggested_models=("llama3.2",),
    ),
}


class LLM(Protocol):
    def stream(self, system: str, messages: list[dict], max_tokens: int) -> Iterator[str]: ...

    def complete(self, system: str, messages: list[dict], max_tokens: int) -> str | None: ...


def provider_base_url(provider_id: str) -> str | None:
    """The provider's endpoint, overridable with e.g. OLLAMA_BASE_URL (a remote Ollama, a proxy)."""
    return os.environ.get(f"{provider_id.upper()}_BASE_URL") or PROVIDERS[provider_id].base_url


def make_llm(provider_id: str, api_key: str, model: str, base_url: str | None = None) -> LLM:
    if provider_id == "anthropic":
        return AnthropicLLM(api_key, model)
    return OpenAICompatibleLLM(provider_id, api_key, model, base_url or provider_base_url(provider_id))


def list_models(provider_id: str, api_key: str, base_url: str | None = None) -> list[str]:
    """Chat models this key can use, from the provider itself. Raises LLMError."""
    provider = PROVIDERS[provider_id]
    if provider.base_url is None:
        return list(provider.suggested_models)
    url = base_url or provider_base_url(provider_id)
    try:
        ids = [m.id for m in _openai_client(api_key, url, local=provider.key_env is None).models.list()]
    except openai.APIError as exc:
        raise _openai_error(exc, provider, "", url) from exc
    ids = [i.removeprefix("models/") for i in ids]
    chat = sorted({i for i in ids if not any(word in i.lower() for word in _NOT_CHAT)})
    if provider_id == "openrouter":  # free models first
        chat.sort(key=lambda i: not i.endswith(":free"))
    return chat


# ---------- Claude ----------

_CLAUDE_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}  # Haiku has no server-side fallback


class AnthropicLLM:
    def __init__(self, api_key: str, model: str, client: Any = None):
        self.model = model
        self._client = client or anthropic.Anthropic(api_key=api_key, max_retries=2)

    def _params(self, system: str, messages: list[dict], max_tokens: int) -> dict[str, Any]:
        params: dict[str, Any] = dict(
            model=self.model, max_tokens=max_tokens, system=system, messages=messages,
            output_config={"effort": "low"},  # short grounded tasks don't need deep reasoning
        )
        if self.model in _CLAUDE_FALLBACK_MODELS:
            # If a safety classifier declines, the API retries on a fallback model in the same call.
            params.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        return params

    def stream(self, system: str, messages: list[dict], max_tokens: int) -> Iterator[str]:
        try:
            with self._client.beta.messages.stream(**self._params(system, messages, max_tokens)) as stream:
                yield from stream.text_stream
                final = stream.get_final_message()
            if final.stop_reason == "refusal":
                yield DECLINED_NOTE
            elif final.stop_reason == "max_tokens":
                yield CUT_OFF_NOTE
        except anthropic.APIError as exc:
            raise _anthropic_error(exc) from exc

    def complete(self, system: str, messages: list[dict], max_tokens: int) -> str | None:
        try:
            response = self._client.beta.messages.create(**self._params(system, messages, max_tokens))
        except anthropic.APIError as exc:
            raise _anthropic_error(exc) from exc
        if response.stop_reason not in ("end_turn", "stop_sequence"):
            return None
        return "".join(b.text for b in response.content if b.type == "text") or None


def _anthropic_error(exc: anthropic.APIError) -> LLMError:
    if isinstance(exc, anthropic.AuthenticationError):
        return LLMError("That Anthropic API key was rejected. Check it in the sidebar.")
    if isinstance(exc, anthropic.PermissionDeniedError):
        return LLMError("This Anthropic API key doesn't have access to the selected model.")
    if isinstance(exc, anthropic.RateLimitError):
        return LLMError("Rate limit reached for this Anthropic API key. Wait a moment and try again.")
    if isinstance(exc, anthropic.APIStatusError):
        return LLMError(f"Claude API error ({exc.status_code}): {exc.message}")
    if isinstance(exc, anthropic.APIConnectionError):
        return LLMError("Couldn't reach the Claude API. Check your connection.")
    return LLMError(f"Claude API error: {exc}")


# ---------- OpenAI-compatible: Gemini, Groq, OpenRouter, OpenAI, Ollama ----------

def _openai_client(api_key: str, base_url: str | None, local: bool = False) -> openai.OpenAI:
    # Ollama ignores the key, but the SDK requires a non-empty one. Retries help with cloud
    # rate limits; a local server that isn't running should fail at once instead.
    return openai.OpenAI(api_key=api_key or "not-needed", base_url=base_url,
                         max_retries=0 if local else 2, timeout=120)


class OpenAICompatibleLLM:
    def __init__(self, provider_id: str, api_key: str, model: str, base_url: str | None):
        self.provider = PROVIDERS[provider_id]
        self.model = model
        self.base_url = base_url
        self._client = _openai_client(api_key, base_url, local=self.provider.key_env is None)

    def _params(self, system: str, messages: list[dict], max_tokens: int) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            self.provider.max_tokens_param: max_tokens,
        }

    def stream(self, system: str, messages: list[dict], max_tokens: int) -> Iterator[str]:
        finish = None
        try:
            for chunk in self._client.chat.completions.create(**self._params(system, messages, max_tokens),
                                                              stream=True):
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.delta and choice.delta.content:
                    yield choice.delta.content
                finish = choice.finish_reason or finish
        except openai.APIError as exc:
            raise _openai_error(exc, self.provider, self.model, self.base_url) from exc
        if finish == "length":
            yield CUT_OFF_NOTE
        elif finish == "content_filter":
            yield DECLINED_NOTE

    def complete(self, system: str, messages: list[dict], max_tokens: int) -> str | None:
        try:
            response = self._client.chat.completions.create(**self._params(system, messages, max_tokens))
        except openai.APIError as exc:
            raise _openai_error(exc, self.provider, self.model, self.base_url) from exc
        if not response.choices or response.choices[0].finish_reason == "content_filter":
            return None
        return response.choices[0].message.content or None


def _openai_error(exc: openai.APIError, provider: Provider, model: str, base_url: str | None) -> LLMError:
    name = provider.label
    if isinstance(exc, openai.AuthenticationError):
        return LLMError(f"That {name} API key was rejected. Check it in the sidebar.")
    if isinstance(exc, openai.PermissionDeniedError):
        return LLMError(f"This {name} key doesn't have access to the model {model}.")
    if isinstance(exc, openai.NotFoundError):
        return LLMError(f"{name} doesn't have a model called {model}. Pick another in the sidebar.")
    if isinstance(exc, openai.RateLimitError):
        return LLMError(f"{name} rate limit or free-tier quota reached. Wait a minute or pick another model.")
    if isinstance(exc, openai.APIStatusError):
        return LLMError(f"{name} API error ({exc.status_code}): {exc.message}")
    if isinstance(exc, openai.APIConnectionError):
        hint = " Is Ollama running? Start it with `ollama serve`." if provider.key_env is None else ""
        return LLMError(f"Couldn't reach {name} at {base_url}.{hint}")
    return LLMError(f"{name} error: {exc}")
