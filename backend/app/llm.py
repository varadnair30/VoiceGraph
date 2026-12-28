"""The one place chat models are created, so every call uses settings the model accepts.

December 2026: gpt-6-luna replaced gpt-4o (answers) and gpt-4o-mini (grading,
rewriting, checking), which OpenAI shuts down on 14 January 2027. Changing the
names alone breaks every question: Luna is a REASONING model, and those refuse
the `temperature=0` used so far (HTTP 400) unless reasoning is turned off.

Why REASONING_EFFORT=none is the default — golden set (32 questions x 3 runs)
and probes of what it doesn't cover:
  - gpt-4o + gpt-4o-mini 95/96, Luna "none" 96/96, Luna "low" 95/96: thinking
    first bought nothing here, and "none" is the quickest.
  - Critic: 24/24 wrong answers rejected (gpt-4o-mini: 23/24).
  - Web queries: a person's name got into 6 of 24 with gpt-4o-mini, 0 with Luna.
"""

from langchain_openai import ChatOpenAI

from app.config import settings


def chat_model(name: str) -> ChatOpenAI:
    effort = settings.reasoning_effort
    options = {"reasoning_effort": effort} if effort else {}
    if effort in ("", "none"):
        options["temperature"] = 0  # only allowed while the model isn't reasoning
    return ChatOpenAI(model=name, **options)
