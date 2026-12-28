"""Stage 4 tests — the human web-search gate (interrupt + Command), offline.

A fake searcher returns canned web Documents and records its queries; the
grader is a rule so each test decides when local retrieval "fails". The gate
needs a checkpointer: InMemorySaver here, real SQLite for the durability test.

A paused run is visible two ways, and tests check both: an "__interrupt__"
entry in the stream, and graph.get_state(config).next naming the gate node.
"""

import sqlite3

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import Field

from app.graph.build import build_graph
from app.graph.nodes.contextualize_question import Contextualized
from app.graph.nodes.reflect import Reflection
from app.graph.nodes.web_search import tavily_results_to_documents

QUESTION = "what is the capital of australia?"
LOCAL_DOCS = [
    Document(page_content="A checkpointer saves graph state.", metadata={"source": "langgraph_basics.md"})
]
WEB_DOCS = [
    Document(page_content="Canberra is the capital of Australia.", metadata={"source": "web: https://example.org/au"})
]


class FakeRetriever:
    def invoke(self, query: str):
        return list(LOCAL_DOCS)


class FakeSearcher:
    def __init__(self):
        self.queries: list[str] = []

    def __call__(self, query: str) -> list[Document]:
        self.queries.append(query)
        return list(WEB_DOCS)


class RecordingGrader:
    def __init__(self, rule):
        self.rule = rule
        self.calls = 0

    def __call__(self, question, query, doc):
        self.calls += 1
        return self.rule(question, query, doc)


class RecordingChatModel(GenericFakeChatModel):
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def never_relevant(question, query, doc):
    return False


def make_graph(checkpointer, *, grader_rule=never_relevant, searcher=None, with_gate=True):
    searcher = searcher or FakeSearcher()
    grader = RecordingGrader(grader_rule)
    answer_model = RecordingChatModel(
        messages=iter([AIMessage(content=f"answer {i}") for i in range(1, 10)])
    )
    graph = build_graph(
        model=answer_model,
        grader_model=GenericFakeChatModel(
            messages=iter([AIMessage(content=f"rewrite {i}") for i in range(1, 10)])
        ),
        retriever=FakeRetriever(),
        grader=grader,
        contextualizer=lambda question, history: Contextualized(next_step="search", question=question),
        critic=lambda question, documents, answer: Reflection(critique="", grounded=True),
        max_retrieval_retries=1,
        checkpointer=checkpointer,
        searcher=searcher if with_gate else None,
    )
    return graph, searcher, grader, answer_model


def config(thread_id: str = "t1") -> dict:
    return {"configurable": {"thread_id": thread_id}}


def stream(graph, graph_input, thread_id: str = "t1"):
    """Returns (final values, node path, interrupt payloads) for one run."""
    path, final, interrupts = [], None, []
    for mode, chunk in graph.stream(
        graph_input, config=config(thread_id), stream_mode=["updates", "values"]
    ):
        if mode == "values":
            final = chunk
            interrupts += [i.value for i in chunk.get("__interrupt__", ())]
            continue
        for node, update in chunk.items():
            if node == "__interrupt__":
                interrupts += [i.value for i in update]
            else:
                path.append(node)
    return final, path, interrupts


def ask(graph, question: str = QUESTION, thread_id: str = "t1"):
    return stream(graph, {"messages": [HumanMessage(content=question)]}, thread_id)


def resume(graph, answer, thread_id: str = "t1"):
    return stream(graph, Command(resume=answer), thread_id)


def test_gate_fires_when_the_retrieval_cap_is_hit():
    graph, searcher, _, _ = make_graph(InMemorySaver())
    _, path, interrupts = ask(graph)

    assert graph.get_state(config()).next == ("propose_web_search",)
    assert path[-1] == "grade_documents" and path.count("transform_query") == 1
    assert "web_search" not in path and searcher.queries == []
    payload = interrupts[0]
    assert payload["question"] == QUESTION
    assert payload["query"] == QUESTION  # consent matches action
    assert payload["attempts"] == 2
    assert QUESTION in payload["proposal"] and payload["proposal"].endswith("?")


def test_approve_searches_the_web_and_answers_from_it():
    graph, searcher, grader, answer_model = make_graph(InMemorySaver())
    ask(graph)
    grading_calls_before_resume = grader.calls

    final, path, interrupts = resume(graph, True)

    assert path == ["propose_web_search", "web_search", "generate", "reflect"]
    assert interrupts == []
    assert searcher.queries == [QUESTION]  # the approved question, not a rewrite
    assert final["documents"] == WEB_DOCS
    assert final["messages"][-1].content == "answer 1"
    web_prompt = answer_model.calls[-1][-1].content
    assert "(source: web: https://example.org/au)" in web_prompt
    assert "According to a web search" in web_prompt  # provenance must be spoken
    # Only the gate node re-ran on resume; web results bypass grading.
    assert grader.calls == grading_calls_before_resume
    assert graph.get_state(config()).next == ()


def test_reject_ends_in_the_honest_refusal():
    graph, searcher, _, _ = make_graph(InMemorySaver())
    ask(graph)
    final, path, _ = resume(graph, False)

    assert path == ["propose_web_search", "generate"]  # refusals skip reflect
    assert searcher.queries == []
    assert final["documents"] == []
    assert final["web_search_approved"] is False


@pytest.mark.parametrize("answer", ["yes", 1, "", {"approved": True}])
def test_only_an_explicit_true_approves(answer):
    """The gate fails closed: anything but True is a rejection. (Not None:
    Command(resume=None) means "no resume value" to LangGraph — and trips an
    UnboundLocalError inside langgraph 1.2.12's resume handling.)"""
    graph, searcher, _, _ = make_graph(InMemorySaver())
    ask(graph)
    _, path, _ = resume(graph, answer)

    assert "web_search" not in path
    assert searcher.queries == []


def test_pause_survives_a_process_restart(tmp_path):
    """The money test: graph A pauses at the gate; the 'process dies'; graph B,
    built from scratch on the same SQLite file, resumes and completes."""
    db = tmp_path / "checkpoints.db"

    conn = sqlite3.connect(db, check_same_thread=False)
    graph_a, _, _, _ = make_graph(SqliteSaver(conn))
    _, _, interrupts = ask(graph_a)
    assert interrupts and graph_a.get_state(config()).next == ("propose_web_search",)
    conn.close()  # process dies

    conn = sqlite3.connect(db, check_same_thread=False)
    graph_b, searcher_b, _, _ = make_graph(SqliteSaver(conn))
    pending = graph_b.get_state(config())
    assert pending.next == ("propose_web_search",)
    assert pending.interrupts[0].value["question"] == QUESTION  # chat.py re-shows this

    final, path, _ = resume(graph_b, True)
    conn.close()

    assert path == ["propose_web_search", "web_search", "generate", "reflect"]
    assert searcher_b.queries == [QUESTION]
    assert final["documents"] == WEB_DOCS


def test_approval_does_not_carry_over_to_the_next_turn():
    graph, searcher, _, _ = make_graph(
        InMemorySaver(), grader_rule=lambda question, query, doc: "checkpointer" in question
    )
    ask(graph)
    first, _, _ = resume(graph, True)
    assert first["web_search_approved"] is True

    second, path, interrupts = ask(graph, "what is a checkpointer?")

    assert interrupts == [] and "propose_web_search" not in path
    assert second["web_search_approved"] is False
    assert second["documents"] == LOCAL_DOCS
    assert searcher.queries == [QUESTION]  # only turn 1 searched the web


def test_happy_path_never_reaches_the_gate():
    graph, searcher, _, answer_model = make_graph(
        InMemorySaver(), grader_rule=lambda question, query, doc: True
    )
    final, path, interrupts = ask(graph)

    assert interrupts == []
    # Local documents: no "according to a web search" instruction.
    assert "web search" not in answer_model.calls[-1][-1].content
    assert "propose_web_search" not in path
    assert graph.get_state(config()).next == ()
    assert final["messages"][-1].content == "answer 1"
    assert searcher.queries == []


def test_without_a_searcher_the_cap_ends_in_the_refusal_as_before():
    graph, _, _, _ = make_graph(InMemorySaver(), with_gate=False)
    final, path, interrupts = ask(graph)

    assert interrupts == []
    assert path[-1] == "generate"
    assert final["documents"] == []


def test_a_searcher_without_a_checkpointer_is_rejected_at_build_time():
    with pytest.raises(ValueError, match="checkpointer"):
        make_graph(checkpointer=None)


def test_tavily_results_become_citable_web_documents():
    raw = {
        "results": [
            {"url": "https://example.org/au", "title": "Australia", "content": "Canberra is the capital."},
            {"url": "https://example.org/empty", "title": "Empty", "content": ""},  # dropped
        ]
    }
    docs = tavily_results_to_documents(raw)

    assert [d.page_content for d in docs] == ["Canberra is the capital."]
    assert docs[0].metadata["source"] == "web: https://example.org/au"
    assert tavily_results_to_documents({}) == []


def test_asking_for_the_web_when_the_documents_have_something_answers_from_both():
    """Live: "nothing here about working policies, right? Can you check it over
    the web?" — the documents had a loosely relevant chunk, so the web was never
    searched and the answer was "not enough information"."""
    from app.graph.nodes.generate import MIXED_SOURCES_INSTRUCTION

    graph, searcher, _, answer_model = make_graph(InMemorySaver(), grader_rule=lambda q, s, d: True)
    final, path, interrupts = stream(graph, {"messages": [HumanMessage(content="check the web for how leave works")]})

    assert interrupts == []  # asked for in the question: no "Should I search the web?"
    assert path[:4] == ["contextualize_question", "retrieve", "grade_documents", "web_search"]
    assert final["documents"] == LOCAL_DOCS + WEB_DOCS  # documents first, then the web
    assert searcher.queries == ["check the web for how leave works"]
    assert MIXED_SOURCES_INSTRUCTION in answer_model.calls[0][-1].content


def test_without_asking_for_the_web_relevant_documents_are_enough():
    graph, searcher, _, _ = make_graph(InMemorySaver(), grader_rule=lambda q, s, d: True)
    final, path, _ = stream(graph, {"messages": [HumanMessage(content="how does leave work?")]})

    assert "web_search" not in path and searcher.queries == []
    assert final["documents"] == LOCAL_DOCS


def test_asking_for_the_web_when_the_documents_have_nothing_goes_there_after_one_search():
    graph, searcher, grader, _ = make_graph(InMemorySaver())  # nothing ever relevant
    final, path, interrupts = stream(graph, {"messages": [HumanMessage(content="search the web for the capital of australia")]})

    assert "transform_query" not in path  # no rephrasing: the user already asked for the web
    assert path[:5] == ["contextualize_question", "retrieve", "grade_documents", "propose_web_search", "web_search"]
    assert interrupts == [] and final["documents"] == WEB_DOCS


def test_the_web_is_searched_with_the_written_query_and_it_is_recorded():
    """Live: "NWT's dress code" found a school called NWT — the query now names
    the organisation the way the documents do."""
    searcher = FakeSearcher()
    graph = build_graph(
        model=GenericFakeChatModel(messages=iter([AIMessage(content="answer 1")])),
        grader_model=GenericFakeChatModel(messages=iter([])),
        retriever=FakeRetriever(),
        grader=never_relevant,
        contextualizer=lambda question, history: Contextualized(next_step="search", question=question),
        critic=lambda question, documents, answer: Reflection(critique="", grounded=True),
        checkpointer=InMemorySaver(),
        searcher=searcher,
        web_query_writer=lambda question: "NWT Inc. software company dress code policy",
    )
    final, _, _ = stream(graph, {"messages": [HumanMessage(content="search the web for NWT's dress code policy")]})

    assert searcher.queries == ["NWT Inc. software company dress code policy"]
    assert final["web_query"] == "NWT Inc. software company dress code policy"


def test_the_web_query_never_carries_contact_details_or_ids_and_falls_back_to_the_question():
    from app.graph.nodes.web_search import make_llm_web_query, scrub

    assert scrub("NTC offer NTCL/AB12345678901 Xcelerate") == "NTC offer Xcelerate"
    assert scrub("mail asha@example.com or call +91 98765 43210 about NWT") == "mail or call about NWT"
    assert scrub("Is 15 lakh a good salary in 2026?") == "Is 15 lakh a good salary in 2026?"

    class Broken:
        def with_structured_output(self, schema):
            raise RuntimeError("model down")

    write = make_llm_web_query(Broken(), lambda: ["a.pdf"], lambda: "about a")
    assert write("What is NWT's dress code?") == "What is NWT's dress code?"
