"""Stage 2 tests — the self-correcting retrieval loop, fully offline.

Collaborators are injected fakes: a retriever that records every query, a
GenericFakeChatModel for generate and one for transform_query (which
returns "rewrite 1", "rewrite 2", ...), and a stub grader.

The stub grader decides from (question, search_query, document) instead of
popping queued verdicts: grade_documents grades chunks CONCURRENTLY, so
call order within a pass isn't deterministic — a rule keyed on the inputs is.

Node order is observed with stream_mode="updates" (one event per node run).
"""

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from app.config import settings
from app.graph.build import build_graph
from app.graph.nodes.reflect import Reflection
from app.graph.nodes.contextualize_question import Contextualized
from app.graph.nodes.grade_documents import grading_messages

QUESTION = "that thing where the graph decides where to go next"

DOCS = [
    Document(
        page_content="A conditional edge lets a LangGraph graph branch based on state.",
        metadata={"source": "langgraph_basics.md"},
    ),
    Document(
        page_content="Checkpointers persist graph state across invocations.",
        metadata={"source": "langgraph_basics.md"},
    ),
    Document(
        page_content="interrupt() pauses the graph for human approval.",
        metadata={"source": "human_in_the_loop.md"},
    ),
]


class FakeRetriever:
    """Duck-typed stand-in for a vector-store retriever (.invoke(query))."""

    def __init__(self, docs):
        self.docs = docs
        self.seen_queries: list[str] = []

    def invoke(self, query: str):
        self.seen_queries.append(query)
        return list(self.docs)


class StubGrader:
    """(question, search_query, document) -> bool from a rule; records every call."""

    def __init__(self, rule):
        self.rule = rule
        self.calls: list[tuple[str, str, str]] = []

    def __call__(self, question: str, query: str, document: Document) -> bool:
        self.calls.append((question, query, document.page_content))
        return self.rule(question, query, document)


def make_graph(rule, max_retrieval_retries=None):
    retriever = FakeRetriever(DOCS)
    grader = StubGrader(rule)
    graph = build_graph(
        model=GenericFakeChatModel(messages=iter([AIMessage(content="answer [1]")])),
        grader_model=GenericFakeChatModel(
            messages=iter([AIMessage(content=f"rewrite {i}") for i in range(1, 20)])
        ),
        retriever=retriever,
        grader=grader,
        # These tests exercise the retrieval loop, so every question is "clear"
        # (QUESTION contains "that", which trips the vagueness pre-filter).
        contextualizer=lambda question, history: Contextualized(next_step="search", question=question),
        critic=lambda question, documents, answer: Reflection(critique="", grounded=True),
        max_retrieval_retries=max_retrieval_retries,
    )
    return graph, retriever, grader


def run(graph, question: str = QUESTION) -> tuple[dict, list[str]]:
    """Returns (final state, node execution order)."""
    path, final = [], None
    for mode, chunk in graph.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode=["updates", "values"],
    ):
        if mode == "updates":
            path.extend(chunk)
        else:
            final = chunk
    return final, path


def test_happy_path_goes_straight_to_generate():
    graph, retriever, _ = make_graph(rule=lambda question, query, doc: True)
    final, path = run(graph)

    assert path == ["contextualize_question", "retrieve", "grade_documents", "generate", "reflect"]
    assert final.get("retrieval_retries", 0) == 0
    assert final["search_query"] == QUESTION
    assert retriever.seen_queries == [QUESTION]
    assert final["messages"][-1].content == "answer [1]"


def test_one_loop_rewrites_the_query_and_retrieves_again():
    # Nothing is relevant to the user's phrasing; everything is to the rewrite.
    graph, retriever, _ = make_graph(rule=lambda question, query, doc: query == "rewrite 1")
    final, path = run(graph)

    assert path == [
        "contextualize_question",
        "retrieve", "grade_documents", "transform_query",
        "retrieve", "grade_documents", "generate", "reflect",
    ]
    assert final["search_query"] == "rewrite 1"
    assert final["retrieval_retries"] == 1
    assert retriever.seen_queries == [QUESTION, "rewrite 1"]


@pytest.mark.parametrize("cap", [0, 1, 3])
def test_cap_is_enforced_by_the_counter(cap):
    """Termination proof: a grader that NEVER approves still can't loop
    forever — after exactly `cap` rewrites the graph generates and ENDs."""
    graph, retriever, _ = make_graph(rule=lambda question, query, doc: False, max_retrieval_retries=cap)
    final, path = run(graph)

    assert path.count("transform_query") == cap
    assert path[-1] == "generate"
    assert final.get("retrieval_retries", 0) == cap
    assert final["documents"] == []  # generate's honest-refusal path
    assert len(retriever.seen_queries) == cap + 1


def test_default_cap_comes_from_settings():
    graph, _, _ = make_graph(rule=lambda question, query, doc: False)
    final, path = run(graph)

    assert final["retrieval_retries"] == settings.max_retrieval_retries
    assert path.count("transform_query") == settings.max_retrieval_retries


def test_grading_filters_out_irrelevant_documents():
    graph, _, _ = make_graph(rule=lambda question, query, doc: "conditional edge" in doc.page_content)
    final, path = run(graph)

    assert final["documents"] == [DOCS[0]]
    assert "transform_query" not in path


def test_every_document_is_graded_with_the_question_and_the_current_search_query():
    """After a rewrite the grader still sees the user's ORIGINAL question,
    next to the rewrite that retrieved the chunk — the anti-drift contract."""
    graph, _, grader = make_graph(rule=lambda question, query, doc: query == "rewrite 1")
    run(graph)

    all_docs = {doc.page_content for doc in DOCS}
    first_pass = {doc for question, query, doc in grader.calls if query == QUESTION}
    second_pass = {doc for question, query, doc in grader.calls if query == "rewrite 1"}
    assert first_pass == second_pass == all_docs
    assert {question for question, _, _ in grader.calls} == {QUESTION}
    assert len(grader.calls) == 2 * len(DOCS)


def test_a_drifted_rewrite_cannot_rescue_an_unanswerable_question():
    """Every rewrite retrieves chunks, but a grader that judges the QUESTION
    rejects them all -> the loop hits the cap and generate refuses honestly,
    instead of answering whatever the rewrite drifted to."""
    graph, retriever, _ = make_graph(
        rule=lambda question, query, doc: "it" not in question.split()
    )
    final, path = run(graph, question="what is it used for?")

    assert final["documents"] == []
    assert final["retrieval_retries"] == settings.max_retrieval_retries
    assert len(retriever.seen_queries) == settings.max_retrieval_retries + 1


def test_grading_prompt_shows_the_rewrite_only_when_there_is_one():
    doc = DOCS[0]
    first_pass = grading_messages("what is it used for?", "what is it used for?", doc)
    retry = grading_messages("what is it used for?", "applications of agentic RAG", doc)

    assert "Searched as" not in first_pass[-1].content
    assert "User's question: what is it used for?" in retry[-1].content
    assert "Searched as: applications of agentic RAG" in retry[-1].content
