"""app/llm.py — chat models get only the settings they accept. Offline."""

import pytest

from app import llm
from app.config import Settings, settings


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")  # never used: nothing is sent


@pytest.mark.parametrize(
    ("effort", "sent"),
    [
        ("none", {"reasoning_effort": "none", "temperature": 0}),
        # Live: gpt-6-luna answers HTTP 400 to a temperature while it reasons.
        ("low", {"reasoning_effort": "low"}),
        # A model without the setting must not be sent it.
        ("", {"temperature": 0}),
    ],
)
def test_temperature_is_sent_only_when_the_model_is_not_reasoning(monkeypatch, effort, sent):
    monkeypatch.setattr(settings, "reasoning_effort", effort)
    request = llm.chat_model("gpt-6-luna")._get_request_payload("hello")
    assert request["model"] == "gpt-6-luna"
    assert {k: request[k] for k in ("reasoning_effort", "temperature") if k in request} == sent


def test_a_mistyped_effort_is_refused_at_start_up(monkeypatch):
    monkeypatch.setenv("REASONING_EFFORT", "nnone")
    with pytest.raises(ValueError, match="reasoning_effort"):
        Settings(_env_file=None)


def test_the_voice_warm_up_does_not_cap_the_reply(monkeypatch):
    """Live: gpt-6-luna answers max_tokens=1 with HTTP 400, which would stop voice.py at start-up."""
    import langchain_openai

    from app.voice.output import warm_up_models

    calls = []

    class FakeChat:
        def __init__(self, **options):
            self.options = options

        def invoke(self, prompt):
            calls.append(self.options)

        def batch(self, prompts):
            calls.extend(self.options for _ in prompts)

    class FakeEmbeddings:
        def __init__(self, **options): ...

        def embed_query(self, text): ...

    monkeypatch.setattr(llm, "ChatOpenAI", FakeChat)
    monkeypatch.setattr(langchain_openai, "OpenAIEmbeddings", FakeEmbeddings)
    assert warm_up_models() >= 0
    assert len(calls) == 5  # 4 parallel grading calls + 1 answer
    assert not any("max_tokens" in options for options in calls)
