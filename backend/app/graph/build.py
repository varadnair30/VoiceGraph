"""Graph wiring — Stage 1: linear RAG as a graph.

    START ──► retrieve ──► generate ──► END

Why a graph and not an LCEL chain (retriever | prompt | model)?
  - `documents` sits in inspectable STATE between the nodes — you can see
    exactly what was retrieved in every LangSmith trace.
  - Stage 2 adds a conditional edge after retrieve (grade → maybe loop
    back). A chain can't do that; this wiring just gains one edge.

Both the model and retriever are injectable so tests stay fully offline.
"""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.graph.nodes.generate import make_generate_node
from app.graph.nodes.retrieve import make_retrieve_node
from app.graph.state import AgentState
from app.rag.retriever import get_retriever


def build_graph(model: BaseChatModel | None = None, retriever=None):
    model = model or ChatOpenAI(model=settings.generation_model, temperature=0)
    retriever = retriever or get_retriever()

    builder = StateGraph(AgentState)
    builder.add_node("retrieve", make_retrieve_node(retriever))
    builder.add_node("generate", make_generate_node(model))

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    return builder.compile()
