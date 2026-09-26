"""Graph wiring — Stage 2: agentic RAG with a self-correcting retrieval loop.

    START ──► retrieve ──► grade_documents ─┬─(relevant chunks)─────────────► generate ──► END
                 ▲                          ├─(none relevant, cap hit)──────► generate
                 │                          └─(none relevant, retries left)─► transform_query
                 │                                                                  │
                 └──────────────────────────────────────────────────────────────────┘
                                          (the CYCLE)

Stage 1 was a straight line; Stage 2 adds the two things a chain can't do:
  - a CONDITIONAL EDGE: after grading, a plain function reads state and
    picks the next node.
  - a CYCLE: transform_query loops back to retrieve with a rewritten query.

Termination: LLMs grade, COUNTERS terminate. The router compares
`retrieval_retries` (incremented only by transform_query) to the cap, so
the loop ends after at most N rewrites whatever the grader says. When the
cap is hit, `documents` is empty and generate gives its honest "not enough
information" answer — the terminal state is never an error.

Multi-LLM cost pattern: `model` (settings.generation_model) writes answers;
`grader_model` (settings.grader_model, cheaper) grades and rewrites.

All collaborators are injectable so tests stay fully offline:
  - `grader` overrides the LLM grader with any (query, document) -> bool.
  - `max_retrieval_retries` overrides settings.max_retrieval_retries.
"""

from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.graph.nodes.generate import make_generate_node
from app.graph.nodes.grade_documents import Grader, make_grade_documents_node, make_llm_grader
from app.graph.nodes.retrieve import make_retrieve_node
from app.graph.nodes.transform_query import make_transform_query_node
from app.graph.state import AgentState
from app.rag.retriever import get_retriever


def make_route_after_grading(max_retries: int):
    def route_after_grading(state: AgentState) -> Literal["generate", "transform_query"]:
        if state["documents"]:
            return "generate"
        if state.get("retrieval_retries", 0) < max_retries:
            return "transform_query"
        return "generate"  # cap hit: empty documents -> honest refusal

    return route_after_grading


def build_graph(
    model: BaseChatModel | None = None,
    grader_model: BaseChatModel | None = None,
    retriever=None,
    grader: Grader | None = None,
    max_retrieval_retries: int | None = None,
):
    model = model or ChatOpenAI(model=settings.generation_model, temperature=0)
    grader_model = grader_model or ChatOpenAI(model=settings.grader_model, temperature=0)
    grader = grader or make_llm_grader(grader_model)
    retriever = retriever or get_retriever()
    if max_retrieval_retries is None:
        max_retrieval_retries = settings.max_retrieval_retries

    builder = StateGraph(AgentState)
    builder.add_node("retrieve", make_retrieve_node(retriever))
    builder.add_node("grade_documents", make_grade_documents_node(grader))
    builder.add_node(
        "transform_query",
        make_transform_query_node(grader_model, settings.corpus_description),
    )
    builder.add_node("generate", make_generate_node(model))

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents", make_route_after_grading(max_retrieval_retries)
    )
    builder.add_edge("transform_query", "retrieve")  # the cycle
    builder.add_edge("generate", END)

    return builder.compile()
