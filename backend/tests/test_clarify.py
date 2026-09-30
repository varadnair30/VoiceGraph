"""Clarity gate tests — ask back instead of guessing, fully offline.

A stub contextualizer plays the cheap model: it returns scripted verdicts
(clear + standalone question, or unclear + clarifying question) and records
every call, so tests can assert both routing and "no LLM call was made".
"""

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.build import build_graph
from app.graph.nodes.reflect import Reflection
from app.graph.nodes.contextualize_question import Contextualized, might_be_vague

DOCS = [
    Document(
        page_content="A checkpointer saves graph state after every step.",
        metadata={"source": "langgraph_basics.md"},
    )
]
ASK_BACK = "What does 'it' refer to?"


class FakeRetriever:
    def __init__(self):
        self.seen_queries: list[str] = []

    def invoke(self, query: str):
        self.seen_queries.append(query)
        return list(DOCS)


class ScriptedContextualizer:
    """Pops one scripted Contextualized per call; records (question, history)."""

    def __init__(self, *verdicts: Contextualized):
        self.verdicts = list(verdicts)
        self.calls: list[tuple[str, list[str]]] = []

    def __call__(self, question, history):
        self.calls.append((question, [m.content for m in history]))
        assert self.verdicts, f"unexpected contextualize call for {question!r}"
        return self.verdicts.pop(0)


def clear(question: str) -> Contextualized:
    return Contextualized(is_clear=True, question=question)


def unclear(ask_back: str = ASK_BACK) -> Contextualized:
    return Contextualized(is_clear=False, clarifying_question=ask_back)


def make_graph(contextualizer, checkpointer=None):
    retriever = FakeRetriever()
    graph = build_graph(
        model=GenericFakeChatModel(
            messages=iter([AIMessage(content=f"answer {i}") for i in range(1, 10)])
        ),
        grader_model=GenericFakeChatModel(messages=iter([])),  # no rewrites expected
        retriever=retriever,
        grader=lambda question, query, doc: True,
        contextualizer=contextualizer,
        critic=lambda question, documents, answer: Reflection(critique="", grounded=True),
        checkpointer=checkpointer,
    )
    return graph, retriever


def run(graph, question: str, thread_id: str | None = None) -> tuple[dict, list[str]]:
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


def test_vague_opener_is_answered_with_a_clarifying_question_and_no_retrieval():
    contextualizer = ScriptedContextualizer(unclear())
    graph, retriever = make_graph(contextualizer)
    final, path = run(graph, "what is it used for?")

    assert path == ["contextualize_question", "clarify"]
    assert retriever.seen_queries == []  # no chunk got to supply its own answer
    assert final["messages"][-1].content == ASK_BACK
    assert final["documents"] == []


def test_clear_opener_without_references_makes_no_contextualize_call():
    contextualizer = ScriptedContextualizer()  # any call would fail
    graph, retriever = make_graph(contextualizer)
    final, path = run(graph, "what is a checkpointer?")

    assert contextualizer.calls == []
    assert "clarify" not in path
    assert retriever.seen_queries == ["what is a checkpointer?"]


def test_heuristic_false_positive_is_checked_and_passes_through():
    question = "what is a node that routes to another node?"  # "that" trips the filter
    contextualizer = ScriptedContextualizer(clear(question))
    graph, retriever = make_graph(contextualizer)
    final, path = run(graph, question)

    assert len(contextualizer.calls) == 1
    assert path[-2:] == ["generate", "reflect"]
    assert retriever.seen_queries == [question]


def test_ambiguous_follow_up_gets_a_clarifying_question():
    contextualizer = ScriptedContextualizer(unclear("Which other one do you mean?"))
    graph, retriever = make_graph(contextualizer, InMemorySaver())
    run(graph, "what is a checkpointer?", thread_id="t1")
    final, path = run(graph, "what about the other one?", thread_id="t1")

    assert path == ["contextualize_question", "clarify"]
    assert retriever.seen_queries == ["what is a checkpointer?"]  # turn 2 never searched
    assert final["messages"][-1].content == "Which other one do you mean?"


def test_reply_to_a_clarification_resolves_the_original_question():
    """The clarifying question is saved as a real assistant turn, so the
    user's answer is contextualized against it on the next turn."""
    contextualizer = ScriptedContextualizer(
        unclear(), clear("what is the checkpointer used for?")
    )
    graph, retriever = make_graph(contextualizer, InMemorySaver())
    run(graph, "what is it used for?", thread_id="t1")
    final, path = run(graph, "the checkpointer", thread_id="t1")

    question, history = contextualizer.calls[1]
    assert question == "the checkpointer"
    assert history == ["what is it used for?", ASK_BACK]
    assert retriever.seen_queries == ["what is the checkpointer used for?"]
    assert path[-2:] == ["generate", "reflect"]


def test_clarify_turn_does_not_report_the_previous_turns_documents():
    contextualizer = ScriptedContextualizer(unclear())
    graph, _ = make_graph(contextualizer, InMemorySaver())
    first, _ = run(graph, "what is a checkpointer?", thread_id="t1")
    assert first["documents"] == DOCS

    second, _ = run(graph, "explain that", thread_id="t1")

    assert second["documents"] == []


@pytest.mark.parametrize(
    ("question", "flagged"),
    [
        ("what is it used for?", True),
        ("explain that", True),
        ("what are they?", True),
        ("what about the other one?", True),
        ("what is a node that routes?", True),  # false positive by design: the LLM decides
        ("what is a checkpointer?", False),
        ("Hello, VoiceGraph!", False),
        ("is Italy in Europe?", False),  # word boundaries: "It" inside "Italy" doesn't count
    ],
)
def test_vagueness_prefilter(question, flagged):
    assert might_be_vague(question) is flagged
