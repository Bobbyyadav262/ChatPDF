"""Tests for the multi-provider LLM layer."""

import socket
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from rag.llm import PROVIDERS, AnthropicLLM, LLMError, list_models, make_llm, provider_base_url

SYSTEM = "Answer from the sources."
MESSAGES = [{"role": "user", "content": "How much leave?"}]


# ---------- provider registry ----------

def test_registry_has_claude_and_free_options():
    assert "anthropic" in PROVIDERS
    assert {"gemini", "groq", "openrouter", "ollama"} <= {p for p, v in PROVIDERS.items() if v.free}


def test_openai_compatible_providers_have_base_urls():
    for pid, provider in PROVIDERS.items():
        if pid != "anthropic":
            assert provider.base_url and provider.base_url.startswith(("https://", "http://localhost"))


def test_base_url_can_be_overridden_by_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://10.0.0.5:11434/v1")
    assert provider_base_url("ollama") == "http://10.0.0.5:11434/v1"


def test_each_provider_reads_its_own_key_variable():
    envs = [p.key_env for p in PROVIDERS.values() if p.key_env]
    assert len(envs) == len(set(envs))
    assert PROVIDERS["ollama"].key_env is None


# ---------- OpenAI-compatible providers, through the real openai SDK ----------

def _llm(server, key="good-key", model="chat-model"):
    return make_llm("ollama", key, model, base_url=server.url)


def test_stream_yields_the_reply_and_sends_system_prompt_first(fake_llm_server):
    text = "".join(_llm(fake_llm_server).stream(SYSTEM, MESSAGES, max_tokens=500))
    assert text == fake_llm_server.reply
    sent = fake_llm_server.requests[-1]
    assert sent["model"] == "chat-model" and sent["stream"] is True and sent["max_tokens"] == 500
    assert sent["messages"][0] == {"role": "system", "content": SYSTEM}
    assert sent["messages"][1:] == MESSAGES


def test_stream_notes_when_answer_hits_length_limit(fake_llm_server):
    fake_llm_server.finish_reason = "length"
    text = "".join(_llm(fake_llm_server).stream(SYSTEM, MESSAGES, max_tokens=500))
    assert text.endswith("_(Answer was cut off at the length limit.)_")


def test_rejected_key_raises_friendly_error(fake_llm_server):
    with pytest.raises(LLMError, match="rejected"):
        list(_llm(fake_llm_server, key="bad-key").stream(SYSTEM, MESSAGES, max_tokens=500))


def test_unknown_model_raises_friendly_error(fake_llm_server):
    with pytest.raises(LLMError, match="missing-model"):
        list(_llm(fake_llm_server, model="missing-model").stream(SYSTEM, MESSAGES, max_tokens=500))


def test_unreachable_server_raises_friendly_error():
    with socket.socket() as s:  # find a port with nothing listening on it
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    llm = make_llm("ollama", "", "m", base_url=f"http://127.0.0.1:{port}/v1")
    with pytest.raises(LLMError, match="reach"):
        list(llm.stream(SYSTEM, MESSAGES, max_tokens=50))


def test_complete_returns_text(fake_llm_server):
    fake_llm_server.reply = "Can unused annual leave be carried over?"
    assert _llm(fake_llm_server).complete(SYSTEM, MESSAGES, max_tokens=100) == fake_llm_server.reply
    assert fake_llm_server.requests[-1].get("stream") in (None, False)


def test_list_models_keeps_chat_models_and_strips_prefix(fake_llm_server):
    models = list_models("ollama", "good-key", base_url=fake_llm_server.url)
    assert "chat-model" in models and "second-model" in models
    assert not any("embedding" in m for m in models)


def test_list_models_puts_free_models_first_on_openrouter(fake_llm_server):
    models = list_models("openrouter", "good-key", base_url=fake_llm_server.url)
    assert models[0] == "free-model:free"


def test_list_models_with_bad_key_raises(fake_llm_server):
    with pytest.raises(LLMError, match="rejected"):
        list_models("groq", "bad-key", base_url=fake_llm_server.url)


# ---------- Claude (official Anthropic SDK) ----------

class FakeAnthropicMessages:
    def __init__(self, text="Rewritten question?", stop_reason="end_turn"):
        self.text, self.stop_reason, self.calls = text, stop_reason, []

    def _final(self):
        return SimpleNamespace(stop_reason=self.stop_reason,
                               content=[SimpleNamespace(type="text", text=self.text)])

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._final()

    @contextmanager
    def stream(self, **kwargs):
        self.calls.append(kwargs)
        yield SimpleNamespace(text_stream=iter([self.text]), get_final_message=self._final)


def _claude(model="claude-opus-5-5", **kw):
    messages = FakeAnthropicMessages(**kw)
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    return AnthropicLLM("sk-test", model, client=client), messages


def test_claude_complete_uses_refusal_fallback_on_opus():
    llm, messages = _claude()
    assert llm.complete(SYSTEM, MESSAGES, max_tokens=100) == "Rewritten question?"
    assert messages.calls[0]["fallbacks"] == "default"
    assert messages.calls[0]["output_config"] == {"effort": "low"}


def test_claude_haiku_has_no_fallback():
    llm, messages = _claude(model="claude-haiku-5-5")
    llm.complete(SYSTEM, MESSAGES, max_tokens=100)
    assert "fallbacks" not in messages.calls[0]


def test_claude_complete_returns_none_on_refusal():
    llm, _ = _claude(text="", stop_reason="refusal")
    assert llm.complete(SYSTEM, MESSAGES, max_tokens=100) is None


def test_claude_stream_notes_refusal():
    llm, _ = _claude(text="Partial", stop_reason="refusal")
    assert "".join(llm.stream(SYSTEM, MESSAGES, max_tokens=100)).endswith("_The model declined to answer this question._")
