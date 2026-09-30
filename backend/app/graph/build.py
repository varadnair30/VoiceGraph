"""Graph wiring — Stage 3a: agentic RAG with conversation memory.

    START ──► contextualize_question ─┬─(unclear)─► clarify ──► END
                                      │
                                      └─(clear)──► retrieve ──► grade_documents ─┬─(relevant chunks)─────────────► generate ──► END
                                                      ▲                          ├─(none relevant, cap hit)──────► generate
                                                      │                          └─(none relevant, retries left)─► transform_query
                                                      │                                                                  │
                                                      └──────────────────────────────────────────────────────────────────┘
                                                                               (the CYCLE)

Stage 1 was a straight line; Stage 2 added the two things a chain can't do:
  - a CONDITIONAL EDGE: after grading, a plain function reads state and
    picks the next node.
  - a CYCLE: transform_query loops back to retrieve with a rewritten query.

Stage 3a adds MEMORY. With a `checkpointer`, LangGraph saves state after
every step, keyed by the `thread_id` in the invoke config; the next invoke
on that thread resumes from it, so `messages` accumulates the conversation.
That changes the execution model — state now outlives one invoke — hence
the new entry node, contextualize_question, which resolves follow-ups
("how does IT loop?") and resets the per-turn fields. Without a
checkpointer (tests, hello_offline) every invoke is stateless, as before.

The same entry node is a CLARITY GATE: a question with no identifiable
subject ("what is it used for?" as an opener) routes to `clarify`, which
asks the user what they mean and ENDs the turn — no retrieval, so no chunk
gets to supply its own answer to "what is it?".

Termination: LLMs grade, COUNTERS terminate. The router compares
`retrieval_retries` (reset per turn by contextualize_question, incremented
only by transform_query) to the cap, so the loop ends after at most N
rewrites whatever the grader says. When the cap is hit, `documents` is
empty and generate gives its honest "not enough information" answer.

Multi-LLM cost pattern: `model` (settings.generation_model) writes answers;
`grader_model` (settings.grader_model, cheaper) contextualizes, grades and
rewrites.

All collaborators are injectable so tests stay fully offline:
  - `grader` overrides the LLM grader: (question, search_query, document) -> bool.
  - `contextualizer` overrides the LLM contextualizer: (question, history) -> Contextualized.
  - `max_retrieval_retries` / `history_turns` override their settings.
  - `checkpointer` enables memory (SqliteSaver in chat.py, InMemorySaver in tests).
"""

from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.graph.nodes.clarify import clarify
from app.graph.nodes.contextualize_question import (
    Contextualizer,
    make_contextualize_question_node,
    make_llm_contextualizer,
)
from app.graph.nodes.generate import make_generate_node
from app.graph.nodes.grade_documents import Grader, make_grade_documents_node, make_llm_grader
from app.graph.nodes.retrieve import make_retrieve_node
from app.graph.nodes.transform_query import make_transform_query_node
from app.graph.state import AgentState
from app.rag.retriever import get_retriever


def route_after_contextualize(state: AgentState) -> Literal["clarify", "retrieve"]:
    return "clarify" if state["clarification"] else "retrieve"


def make_route_after_grading(max_retries: int):
    def route_after_grading(state: AgentState) -> Literal["generate", "transform_query"]:
        if state["documents"]:
            return "generate"
        if state["retrieval_retries"] < max_retries:
            return "transform_query"
        return "generate"  # cap hit: empty documents -> honest refusal

    return route_after_grading


def build_graph(
    model: BaseChatModel | None = None,
    grader_model: BaseChatModel | None = None,
    retriever=None,
    grader: Grader | None = None,
    contextualizer: Contextualizer | None = None,
    max_retrieval_retries: int | None = None,
    history_turns: int | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
):
    model = model or ChatOpenAI(model=settings.generation_model, temperature=0)
    grader_model = grader_model or ChatOpenAI(model=settings.grader_model, temperature=0)
    grader = grader or make_llm_grader(grader_model)
    contextualizer = contextualizer or make_llm_contextualizer(grader_model)
    retriever = retriever or get_retriever()
    if max_retrieval_retries is None:
        max_retrieval_retries = settings.max_retrieval_retries
    if history_turns is None:
        history_turns = settings.history_turns

    builder = StateGraph(AgentState)
    builder.add_node(
        "contextualize_question",
        make_contextualize_question_node(contextualizer, history_turns),
    )
    builder.add_node("clarify", clarify)
    builder.add_node("retrieve", make_retrieve_node(retriever))
    builder.add_node("grade_documents", make_grade_documents_node(grader))
    builder.add_node(
        "transform_query",
        make_transform_query_node(grader_model, settings.corpus_description),
    )
    builder.add_node("generate", make_generate_node(model, history_turns))

    builder.add_edge(START, "contextualize_question")
    builder.add_conditional_edges("contextualize_question", route_after_contextualize)
    builder.add_edge("clarify", END)
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents", make_route_after_grading(max_retrieval_retries)
    )
    builder.add_edge("transform_query", "retrieve")  # the cycle
    builder.add_edge("generate", END)

    return builder.compile(checkpointer=checkpointer)
