"""Stage 3b tests — reflect, the answer critic (cycle 2), fully offline.

A scripted critic returns queued verdicts (reflect runs once per generate,
sequentially, so a queue is deterministic) and records what it was shown.
The answer model is a recording fake, so tests can assert that the
regeneration prompt actually carried the rejected answer and the critique.
"""

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from app.graph.build import build_graph
from app.graph.nodes.contextualize_question import Contextualized
from app.graph.nodes.reflect import Reflection, overrule_false_rejection

DOCS = [
    Document(
        page_content="A checkpointer saves graph state after every step.",
        metadata={"source": "langgraph_basics.md"},
    )
]
CRITIQUE = "The answer claims checkpointers encrypt state; chunk [1] only says they save it."


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, query: str):
        return list(self.docs)


class RecordingChatModel(GenericFakeChatModel):
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class ScriptedCritic:
    """Pops one verdict per call (True = grounded); records (question, docs, answer)."""

    def __init__(self, *verdicts: bool):
        self.verdicts = list(verdicts)
        self.calls: list[tuple[str, list[Document], str]] = []

    def __call__(self, question, documents, answer):
        self.calls.append((question, documents, answer))
        assert self.verdicts, f"unexpected reflect call for answer {answer!r}"
        grounded = self.verdicts.pop(0)
        return Reflection(critique="" if grounded else CRITIQUE, grounded=grounded)


def make_graph(critic, *, docs=DOCS, max_generation_retries=None, checkpointer=None):
    answer_model = RecordingChatModel(
        messages=iter([AIMessage(content=f"answer {i}") for i in range(1, 10)])
    )
    graph = build_graph(
        model=answer_model,
        grader_model=GenericFakeChatModel(messages=iter([])),  # no rewrites expected
        retriever=FakeRetriever(docs),
        grader=lambda question, query, doc: True,
        contextualizer=lambda question, history: Contextualized(next_step="search", question=question),
        critic=critic,
        max_retrieval_retries=0,
        max_generation_retries=max_generation_retries,
        checkpointer=checkpointer,
    )
    return graph, answer_model


def run(graph, question: str = "what does a checkpointer do?", thread_id=None):
    config = {"configurable": {"thread_id": thread_id}} if thread_id else None
    path, final = [], None
    for mode, chunk in graph.stream(
        {"messages": [HumanMessage(content=question)]},
        config=config,
        stream_mode=["updates", "values"],
    ):
        if mode == "updates":
            path.extend(chunk)
        else:
            final = chunk
    return final, path


def ai_answers(state) -> list[str]:
    return [m.content for m in state["messages"] if m.type == "ai"]


def test_grounded_answer_goes_straight_to_end():
    critic = ScriptedCritic(True)
    graph, _ = make_graph(critic)
    final, path = run(graph)

    assert path[-2:] == ["generate", "reflect"]
    assert final["generation_retries"] == 0
    assert final["answer_critique"] == ""
    assert ai_answers(final) == ["answer 1"]


def test_ungrounded_answer_is_regenerated_with_the_critique():
    critic = ScriptedCritic(False, True)
    graph, answer_model = make_graph(critic)
    final, path = run(graph)

    assert path[-4:] == ["generate", "reflect", "generate", "reflect"]
    # The regeneration prompt carried the rejected answer AND the critique —
    # feedback, not a bare retry (which would repeat itself at temperature=0).
    correction_prompt = answer_model.calls[1][-1].content
    assert "Your previous answer:\nanswer 1" in correction_prompt
    assert CRITIQUE in correction_prompt
    assert final["generation_retries"] == 1
    assert final["answer_critique"] == ""


def test_rejected_draft_is_replaced_not_kept_in_history():
    """Regeneration reuses the rejected message's id, so add_messages replaces
    it: the permanent conversation only has the answer the user got."""
    graph, _ = make_graph(ScriptedCritic(False, True))
    final, _ = run(graph)

    assert ai_answers(final) == ["answer 2"]
    assert [m.type for m in final["messages"]] == ["human", "ai"]


@pytest.mark.parametrize("cap", [0, 1, 2])
def test_regeneration_cap_is_enforced_by_the_counter(cap):
    """Termination proof: a critic that NEVER approves still can't loop —
    exactly `cap` regenerations, then the last answer stands."""
    critic = ScriptedCritic(*([False] * (cap + 1)))
    graph, _ = make_graph(critic, max_generation_retries=cap)
    final, path = run(graph)

    assert path.count("generate") == cap + 1
    assert path.count("reflect") == cap + 1
    assert final["generation_retries"] == cap
    assert final["answer_critique"] == CRITIQUE  # the objection is still on record
    assert ai_answers(final) == [f"answer {cap + 1}"]


def test_refusal_is_never_critiqued():
    critic = ScriptedCritic()  # any call would fail
    graph, _ = make_graph(critic, docs=[])  # nothing retrieved -> honest refusal
    final, path = run(graph)

    assert "reflect" not in path
    assert path[-1] == "generate"
    assert critic.calls == []


def test_critic_sees_the_question_the_numbered_chunks_and_the_answer():
    critic = ScriptedCritic(True)
    graph, _ = make_graph(critic)
    run(graph, question="what does a checkpointer do?")

    question, documents, answer = critic.calls[0]
    assert question == "what does a checkpointer do?"
    assert documents == DOCS
    assert answer == "answer 1"


def test_generation_counters_reset_each_turn():
    critic = ScriptedCritic(False, True, True)
    graph, answer_model = make_graph(critic, checkpointer=InMemorySaver())
    first, _ = run(graph, thread_id="t1")
    assert first["generation_retries"] == 1

    second, path = run(graph, "and what does it save?", thread_id="t1")

    assert second["generation_retries"] == 0
    assert second["answer_critique"] == ""
    assert path.count("generate") == 1
    # Turn 2's first generate is a fresh answer, not a "correction" of turn 1.
    assert "Your previous answer" not in answer_model.calls[-1][-1].content


def test_clarify_turns_are_never_reflected():
    critic = ScriptedCritic()  # any call would fail
    graph = build_graph(
        model=GenericFakeChatModel(messages=iter([])),
        grader_model=GenericFakeChatModel(messages=iter([])),
        retriever=FakeRetriever(DOCS),
        grader=lambda question, query, doc: True,
        contextualizer=lambda question, history: Contextualized(
            next_step="ask_back", clarifying_question="What does 'it' refer to?"
        ),
        critic=critic,
    )
    _, path = run(graph, "what is it used for?")

    assert path == ["contextualize_question", "clarify"]
    assert critic.calls == []


def rejection(*claims: str) -> Reflection:
    return Reflection(critique="Not grounded.", unsupported_claims=list(claims), grounded=False)


def test_a_rejection_quoting_only_gaps_is_overruled():
    """Stage 6, live: "the letter doesn't say what happens if you don't
    accept it" was rejected as unsupported — by a critique that agreed the
    chunks say nothing about it."""
    for claim in ("The offer letter doesn't say what happens if you don't accept it.",
                  "I don't have enough information to compare them.",
                  "The notice period for trainees is not specified."):
        assert overrule_false_rejection(rejection(claim)).grounded is True


def test_gaps_are_recognised_with_a_curly_apostrophe():
    """gpt-6-luna writes "doesn’t"; gpt-4o wrote "doesn't"."""
    for claim in ("The offer letter doesn’t say what happens if you decline it.",
                  "The documents don’t explicitly state a monthly figure.",
                  "I can’t confirm that from the letter."):
        assert overrule_false_rejection(rejection(claim)).grounded is True


def test_a_rejection_quoting_nothing_is_overruled():
    """No claim to quote means a completeness or clarity gripe, not grounding."""
    assert overrule_false_rejection(rejection()).grounded is True


def test_a_rejection_quoting_a_real_claim_stands():
    verdict = rejection("The maximum CTC could be 4,12,500.", "The letter doesn't say how bonuses are paid.")
    assert overrule_false_rejection(verdict) == verdict
    assert overrule_false_rejection(rejection("If you do not accept, the terms would not apply.")).grounded is False


def test_the_guard_never_rejects_a_pass():
    passed = Reflection(critique="", unsupported_claims=["anything"], grounded=True)
    assert overrule_false_rejection(passed) == passed


def test_gaps_with_an_adverb_are_gaps_too():
    """Live: "...does not explicitly state that this amount is part of the
    CTC" and "the chunks do not explicitly define the CTC" were rejected."""
    for claim in ("It does not explicitly state that this amount is part of the CTC.",
                  "The chunks do not explicitly define the Cost to Company.",
                  "The bonus is not clearly specified.",
                  'The term "CTC" is not used in the provided context.'):
        assert overrule_false_rejection(rejection(claim)).grounded is True
