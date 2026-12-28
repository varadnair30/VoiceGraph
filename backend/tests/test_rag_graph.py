"""Stage 1 tests — retrieve -> generate as a graph, fully offline.

All collaborators are injected fakes: the retriever returns canned
Documents, the model is a GenericFakeChatModel. No OpenAI, no Qdrant.
Since Stage 2 the graph also grades documents; here the grader passes
everything, so these tests still exercise the straight retrieve -> generate
path (the loop itself is covered in test_agentic_rag.py).
"""

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from app.graph.build import build_graph
from app.graph.nodes.reflect import Reflection
from app.graph.nodes.contextualize_question import Contextualized

CANNED_DOCS = [
    Document(
        page_content="A conditional edge lets a LangGraph graph branch based on state.",
        metadata={"source": "langgraph_basics.md"},
    ),
    Document(
        page_content="Checkpointers persist graph state across invocations.",
        metadata={"source": "langgraph_basics.md"},
    ),
]


class FakeRetriever:
    """Duck-typed stand-in for a vector-store retriever (.invoke(query))."""

    def __init__(self, docs):
        self.docs = docs
        self.seen_queries: list[str] = []

    def invoke(self, query: str):
        self.seen_queries.append(query)
        return self.docs


def make_graph(reply: str = "A conditional edge branches on state [1]."):
    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content=reply)]))
    retriever = FakeRetriever(CANNED_DOCS)
    graph = build_graph(
        model=fake_model,
        grader_model=GenericFakeChatModel(messages=iter([])),  # never called: no rewrites
        retriever=retriever,
        grader=lambda question, query, doc: True,
        contextualizer=lambda question, history: Contextualized(next_step="search", question=question),
        critic=lambda question, documents, answer: Reflection(critique="", grounded=True),
    )
    return graph, retriever


def test_retrieve_then_generate_returns_cited_answer():
    graph, _ = make_graph()
    result = graph.invoke({"messages": [HumanMessage(content="What is a conditional edge?")]})

    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert last.content == "A conditional edge branches on state [1]."


def test_retrieve_populates_documents_in_state():
    """The whole point of RAG-as-a-graph: documents are inspectable state
    between nodes, not hidden inside a chain."""
    graph, _ = make_graph()
    result = graph.invoke({"messages": [HumanMessage(content="What is a conditional edge?")]})

    assert result["documents"] == CANNED_DOCS


def test_retriever_is_queried_with_the_latest_human_message():
    graph, retriever = make_graph()
    graph.invoke({"messages": [HumanMessage(content="What is a conditional edge?")]})

    assert retriever.seen_queries == ["What is a conditional edge?"]
