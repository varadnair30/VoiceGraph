"""Stage 3a tests — conversation memory (checkpointer + threads), fully offline.

InMemorySaver for most tests; a real SqliteSaver on a tmp_path file for the
restart test (proves state — including Document objects — round-trips
through serialization, not just that the happy path works).

Every invoke on a checkpointed graph needs {"configurable": {"thread_id": ...}}.
"""

import sqlite3

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import Field

from app.graph.build import build_graph
from app.graph.nodes.reflect import Reflection
from app.graph.nodes.contextualize_question import Contextualized

DOCS = [
    Document(
        page_content="A conditional edge routes to the next node based on state.",
        metadata={"source": "langgraph_basics.md"},
    ),
    Document(
        page_content="A retry counter in state caps the loop so it always terminates.",
        metadata={"source": "agentic_rag.md"},
    ),
]


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.seen_queries: list[str] = []

    def invoke(self, query: str):
        self.seen_queries.append(query)
        return list(self.docs)


class RecordingChatModel(GenericFakeChatModel):
    """GenericFakeChatModel that also records the messages of every call."""

    calls: list[list[BaseMessage]] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def replies(*texts: str):
    return iter([AIMessage(content=t) for t in texts])


class StubContextualizer:
    """Returns queued standalone questions (contextualize runs once per turn,
    sequentially, so a queue is deterministic) and records every call. An
    unexpected call fails the test."""

    def __init__(self, standalones=()):
        self.standalones = list(standalones)
        self.calls: list[tuple[str, list[str]]] = []

    def __call__(self, question, history):
        self.calls.append((question, [m.content for m in history]))
        assert self.standalones, f"unexpected contextualize call for {question!r}"
        return Contextualized(is_clear=True, question=self.standalones.pop(0))


def make_graph(
    checkpointer,
    *,
    grader_rule=lambda question, query, doc: True,
    standalones=(),
    rewrites=(),
    contextualizer=None,
    history_turns=None,
):
    """generate replies "answer 1", "answer 2", ...; contextualize returns
    `standalones` in order; transform_query returns `rewrites` in order."""
    retriever = FakeRetriever(DOCS)
    answer_model = RecordingChatModel(messages=replies(*(f"answer {i}" for i in range(1, 10))))
    graph = build_graph(
        model=answer_model,
        grader_model=GenericFakeChatModel(messages=replies(*rewrites)),
        retriever=retriever,
        grader=grader_rule,
        contextualizer=contextualizer or StubContextualizer(standalones),
        critic=lambda question, documents, answer: Reflection(critique="", grounded=True),
        max_retrieval_retries=2,
        history_turns=history_turns,
        checkpointer=checkpointer,
    )
    return graph, retriever, answer_model


def ask(graph, thread_id: str, question: str) -> dict:
    return graph.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"configurable": {"thread_id": thread_id}},
    )


def contents(messages: list[BaseMessage]) -> list[str]:
    return [m.content for m in messages]


def test_second_turn_sees_the_first_exchange():
    contextualizer = StubContextualizer(["what is a conditional edge used for?"])
    graph, _, answer_model = make_graph(InMemorySaver(), contextualizer=contextualizer)
    ask(graph, "t1", "what is a conditional edge?")
    final = ask(graph, "t1", "what is it used for?")

    assert contents(final["messages"]) == [
        "what is a conditional edge?", "answer 1", "what is it used for?", "answer 2",
    ]
    # The follow-up is resolved WITH the history...
    assert contextualizer.calls == [("what is it used for?", ["what is a conditional edge?", "answer 1"])]
    # ...and answered WITHOUT it: generate gets only the standalone question
    # (live, history made it answer the previous turn's question).
    second_call = answer_model.calls[1]
    assert [m.type for m in second_call] == ["system", "human"]
    assert "answer 1" not in contents(second_call)[-1]


def test_first_turn_makes_no_contextualize_call():
    contextualizer = StubContextualizer()
    graph, retriever, _ = make_graph(InMemorySaver(), contextualizer=contextualizer)
    final = ask(graph, "t1", "what is a conditional edge?")

    assert contextualizer.calls == []
    assert final["question"] == "what is a conditional edge?"
    assert retriever.seen_queries == ["what is a conditional edge?"]


def test_follow_up_is_contextualized_before_retrieval():
    standalone = "how is the agentic RAG retry loop capped?"
    graph, retriever, answer_model = make_graph(InMemorySaver(), standalones=[standalone])
    ask(graph, "t1", "what is agentic RAG?")
    final = ask(graph, "t1", "how is it capped?")

    assert retriever.seen_queries == ["what is agentic RAG?", standalone]
    assert final["question"] == standalone
    # generate answers the SAME resolved question retrieval searched for.
    assert f"Question: {standalone}" in answer_model.calls[1][-1].content
    # The rewrite lives in `question`; the conversation keeps the user's words.
    assert contents(final["messages"])[-2] == "how is it capped?"


def test_retry_state_resets_each_turn():
    """Turn 1 exhausts the retry budget; turn 2 must start from 0 and
    search ITS question — not turn 1's last rewrite."""
    graph, retriever, _ = make_graph(
        InMemorySaver(),
        grader_rule=lambda question, query, doc: "checkpointer" in query,
        rewrites=["rewrite 1", "rewrite 2"],
        standalones=["what is a checkpointer?"],
    )
    first = ask(graph, "t1", "what is the capital of australia?")
    assert first["retrieval_retries"] == 2

    second = ask(graph, "t1", "what is a checkpointer?")

    assert second["retrieval_retries"] == 0
    assert second["search_query"] == "what is a checkpointer?"
    assert retriever.seen_queries[-1] == "what is a checkpointer?"


def test_documents_do_not_leak_across_turns():
    """Turn 1 is answered from documents; turn 2 is unanswerable, so it must
    end with NO documents (honest refusal) — not turn 1's chunks."""
    graph, _, _ = make_graph(
        InMemorySaver(),
        grader_rule=lambda question, query, doc: "conditional" in query,
        standalones=["capital of Australia"],
        rewrites=["rewrite 1", "rewrite 2"],
    )
    first = ask(graph, "t1", "what is a conditional edge?")
    assert first["documents"] == DOCS

    second = ask(graph, "t1", "what is the capital of australia?")

    assert second["documents"] == []
    assert second["retrieval_retries"] == 2


def test_threads_are_isolated():
    graph, _, answer_model = make_graph(
        InMemorySaver(), standalones=["what is a conditional edge used for?"]
    )
    ask(graph, "alice", "what is a conditional edge?")
    ask(graph, "alice", "what is it used for?")
    final = ask(graph, "bob", "what is a checkpointer?")

    assert contents(final["messages"]) == ["what is a checkpointer?", "answer 3"]
    bob_call = answer_model.calls[2]
    assert [m.type for m in bob_call] == ["system", "human"]  # no alice history
    assert "what is a checkpointer?" in bob_call[-1].content


def test_the_rewriter_sees_only_the_last_n_exchanges():
    contextualizer = StubContextualizer(["question 2", "question 3"])
    graph, _, _ = make_graph(InMemorySaver(), history_turns=1, contextualizer=contextualizer)
    ask(graph, "t1", "question 1")
    ask(graph, "t1", "question 2")
    ask(graph, "t1", "question 3")

    assert contextualizer.calls[-1] == ("question 3", ["question 2", "answer 2"])


def test_conversation_survives_a_restart(tmp_path):
    db = tmp_path / "checkpoints.db"

    conn = sqlite3.connect(db, check_same_thread=False)
    graph, _, _ = make_graph(SqliteSaver(conn))
    ask(graph, "t1", "what is a conditional edge?")
    conn.close()  # "process exits"

    conn = sqlite3.connect(db, check_same_thread=False)
    contextualizer = StubContextualizer(["what is a conditional edge used for?"])
    graph, _, _ = make_graph(SqliteSaver(conn), contextualizer=contextualizer)
    config = {"configurable": {"thread_id": "t1"}}
    restored = graph.get_state(config).values
    final = ask(graph, "t1", "what is it used for?")
    conn.close()

    # Documents round-tripped through serialization as real Document objects.
    assert restored["documents"] == DOCS
    assert all(isinstance(doc, Document) for doc in restored["documents"])
    assert contents(final["messages"])[:2] == ["what is a conditional edge?", "answer 1"]
    assert contextualizer.calls[0][1] == ["what is a conditional edge?", "answer 1"]
