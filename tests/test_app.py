"""Smoke-test the Streamlit app headlessly in free mode (no API key)."""

from streamlit.testing.v1 import AppTest


def test_app_answers_sample_question_with_page_citation(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception
    assert [m.value for m in at.metric][:3] == ["1", "6", "6"]

    at.chat_input[0].set_value("How many days of annual leave do I get?").run()
    assert not at.exception
    answer = at.chat_message[-1].markdown[0].value
    assert "27 days" in answer and "[S1]" in answer
    assert any("p. 3" in m.value for m in at.chat_message[-1].markdown)


def test_follow_up_question_is_answered_from_context(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    at.chat_input[0].set_value("How many days of annual leave do I get?").run()
    at.chat_input[0].set_value("Can I carry them over?").run()
    assert not at.exception
    answer = at.chat_message[-1].markdown[0].value
    assert "carried over" in answer and "[S1]" in answer


def test_other_provider_answers_through_openai_compatible_api(monkeypatch, fake_llm_server):
    # "Ollama" is the no-key provider; point it at the fake OpenAI-compatible server.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_BASE_URL", fake_llm_server.url)
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    at.selectbox(key="provider").set_value("ollama").run()
    assert at.selectbox(key="model_ollama").value == "chat-model"  # listed from the server

    at.chat_input[0].set_value("How many days of annual leave do I get?").run()
    assert not at.exception
    answer = at.chat_message[-1].markdown[0].value
    assert answer == fake_llm_server.reply
    assert any("p. 3" in m.value for m in at.chat_message[-1].markdown)
    sent = fake_llm_server.requests[-1]
    assert sent["model"] == "chat-model" and "<source" in sent["messages"][-1]["content"]


def test_owner_key_over_limit_falls_back_to_free_mode_without_calling_api(monkeypatch):
    # A host-provided key with a per-session limit of 0: the app must not call Claude.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-a-real-key")
    monkeypatch.setenv("OWNER_KEY_MAX_PER_SESSION", "0")
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception

    at.chat_input[0].set_value("How many days of annual leave do I get?").run()
    assert not at.exception
    assert any("limit" in i.value.lower() for i in at.info)
    answer = at.chat_message[-1].markdown[0].value
    assert "27 days" in answer and "[S1]" in answer
