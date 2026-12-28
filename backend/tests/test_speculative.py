"""Stage 8 tests — the search + grading run while a follow-up's rewrite is out.

Reused only when the rewrite comes back unchanged; otherwise thrown away, so
answers are identical with it on or off. Fully offline.
"""

import threading
import time

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.build import build_graph
from app.graph.nodes.contextualize_question import Contextualized, same_question
from app.graph.nodes.reflect import Reflection

LEAVE = Document(page_content="Casual leave is 12 days.", metadata={"source": "handbook.md"})
NOTICE = Document(page_content="Notice is 30 days.", metadata={"source": "handbook.md"})


class Retriever:
    def __init__(self):
        self.queries: list[str] = []
        self.lock = threading.Lock()

    def invoke(self, query):
        with self.lock:
            self.queries.append(query)
        return [LEAVE, NOTICE]


class Grader:
    """Relevant when the chunk's first word appears in the question or the search;
    slow like an LLM."""

    def __init__(self):
        self.calls: list[str] = []
        self.lock = threading.Lock()

    def __call__(self, question, query, doc):
        time.sleep(0.05)
        with self.lock:
            self.calls.append(question)
        return doc.page_content.split()[0].lower() in f"{question} {query}".lower()


def graph_with(rewrites, retriever, grader):
    rewrites = iter(rewrites)
    return build_graph(
        model=GenericFakeChatModel(messages=iter([AIMessage(content=f"answer {i}") for i in range(1, 9)])),
        grader_model=GenericFakeChatModel(messages=iter([AIMessage(content="notice period rules")])),
        retriever=retriever,
        grader=grader,
        contextualizer=lambda question, history: Contextualized(next_step="search", question=next(rewrites)),
        critic=lambda question, documents, answer: Reflection(critique="", grounded=True),
        checkpointer=InMemorySaver(),
    )


def ask(graph, question):
    return graph.invoke({"messages": [HumanMessage(content=question)]}, {"configurable": {"thread_id": "t1"}})


def test_an_unchanged_follow_up_reuses_the_early_search_and_grading():
    retriever, grader = Retriever(), Grader()
    graph = graph_with(["Casual leave: how many days?"], retriever, grader)
    ask(graph, "what is the notice period?")  # first message: no rewrite call, no early search
    retriever.queries.clear(), grader.calls.clear()

    final = ask(graph, "casual leave, how many days?")

    assert retriever.queries == ["casual leave, how many days?"]  # searched ONCE, early
    assert len(grader.calls) == 2  # graded once — not again by grade_documents
    assert final["documents"] == [LEAVE] and final["prefetched"] is None


def test_a_changed_rewrite_throws_the_early_work_away():
    retriever, grader = Retriever(), Grader()
    graph = graph_with(["How long is the notice period for managers?"], retriever, grader)
    ask(graph, "what is casual leave?")
    retriever.queries.clear(), grader.calls.clear()

    final = ask(graph, "what about managers?")
    time.sleep(0.2)  # let the discarded early grading finish before reading the logs

    assert "How long is the notice period for managers?" in retriever.queries  # the real search ran
    assert final["question"] == "How long is the notice period for managers?"
    assert final["documents"] == [NOTICE]  # graded against the REWRITE, not the user's words


def test_vague_follow_ups_and_first_messages_are_not_searched_early():
    retriever, grader = Retriever(), Grader()
    graph = graph_with(["How many casual leave days are there?"], retriever, grader)
    ask(graph, "what is casual leave?")  # first message
    assert retriever.queries == ["what is casual leave?"]
    retriever.queries.clear()

    ask(graph, "how many days of it?")  # "it": vague — usually rewritten or asked back
    time.sleep(0.2)
    assert retriever.queries == ["How many casual leave days are there?"]


def test_a_retry_after_an_early_miss_searches_the_rephrased_query():
    retriever, grader = Retriever(), Grader()
    graph = graph_with(["Are there rules for remote work?"], retriever, grader)
    ask(graph, "what is casual leave?")
    retriever.queries.clear()

    final = ask(graph, "are there rules for remote work?")  # nothing relevant: rephrase and search again

    assert retriever.queries == ["are there rules for remote work?", "notice period rules"]
    assert final["documents"] == [NOTICE] and final["retrieval_retries"] == 1


def test_same_question_ignores_case_punctuation_and_a_leading_and():
    assert same_question("and casual leave, how many days?", "Casual leave — how many days?")
    assert same_question("Okay. So what is the notice period", "What is the notice period?")
    assert not same_question("what about managers?", "What is the notice period for managers?")
