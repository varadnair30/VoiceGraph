"""Graph wiring — Stage 3b: agentic RAG with memory and answer reflection.

    START ──► contextualize_question ─┬─(unclear)─► clarify ──► END
                                      │
                                      └─(clear)──► retrieve ──► grade_documents ─┬─(relevant chunks)─────────────► generate
                                                      ▲                          ├─(none relevant, cap hit)──────► generate
                                                      │                          └─(none relevant, retries left)─► transform_query
                                                      │                                                                  │
                                                      └──────────────────────────────────────────────────────────────────┘
                                                                               (CYCLE 1: retrieval)

    generate ─┬─(no documents: honest refusal)──► END
              └─(documents)──► reflect ─┬─(grounded, or regeneration cap hit)──► END
                    ▲                   │
                    └───────────────────┘  (not grounded, retries left)  (CYCLE 2: generation)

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

Stage 3b adds REFLECTION, a second, smaller cycle (Self-RAG): `reflect`
checks the answer against the chunks; an ungrounded answer goes back to
`generate` WITH the critique, which rewrites it. Refusals skip reflect.

Termination: LLMs judge, COUNTERS terminate — in both cycles. Each counter
is reset per turn by contextualize_question and incremented only by the node
that performs the retry (transform_query: rewrites; generate: regenerations),
and a router compares it to its cap. Whatever the grader or critic says,
each cycle runs at most N extra times. When the retrieval cap is hit,
`documents` is empty and generate gives its honest "not enough information"
answer; when the generation cap is hit, the last answer stands and
`answer_critique` still records what the critic objected to.

Multi-LLM cost pattern: `model` (settings.generation_model) writes answers;
`grader_model` (settings.grader_model, cheaper) contextualizes, grades,
rewrites and critiques.

All collaborators are injectable so tests stay fully offline:
  - `grader` overrides the LLM grader: (question, search_query, document) -> bool.
  - `contextualizer` overrides the LLM contextualizer: (question, history) -> Contextualized.
  - `critic` overrides the LLM critic: (question, documents, answer) -> Reflection.
  - `max_retrieval_retries` / `max_generation_retries` / `history_turns`
    override their settings.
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
from app.graph.nodes.reflect import Critic, make_llm_critic, make_reflect_node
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


def route_after_generate(state: AgentState) -> Literal["reflect", "__end__"]:
    # Never critique a refusal: with no documents there is nothing to be
    # grounded in, and pressure to "fix" it could only produce improvisation.
    return "reflect" if state["documents"] else END


def make_route_after_reflect(max_retries: int):
    def route_after_reflect(state: AgentState) -> Literal["generate", "__end__"]:
        if not state["answer_critique"]:
            return END  # grounded
        if state["generation_retries"] < max_retries:
            return "generate"  # regenerate with the critique
        return END  # cap hit: the last answer stands

    return route_after_reflect


def build_graph(
    model: BaseChatModel | None = None,
    grader_model: BaseChatModel | None = None,
    retriever=None,
    grader: Grader | None = None,
    contextualizer: Contextualizer | None = None,
    critic: Critic | None = None,
    max_retrieval_retries: int | None = None,
    max_generation_retries: int | None = None,
    history_turns: int | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
):
    model = model or ChatOpenAI(model=settings.generation_model, temperature=0)
    grader_model = grader_model or ChatOpenAI(model=settings.grader_model, temperature=0)
    grader = grader or make_llm_grader(grader_model)
    contextualizer = contextualizer or make_llm_contextualizer(grader_model)
    critic = critic or make_llm_critic(grader_model)
    retriever = retriever or get_retriever()
    if max_retrieval_retries is None:
        max_retrieval_retries = settings.max_retrieval_retries
    if max_generation_retries is None:
        max_generation_retries = settings.max_generation_retries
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
    builder.add_node("reflect", make_reflect_node(critic))

    builder.add_edge(START, "contextualize_question")
    builder.add_conditional_edges("contextualize_question", route_after_contextualize)
    builder.add_edge("clarify", END)
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents", make_route_after_grading(max_retrieval_retries)
    )
    builder.add_edge("transform_query", "retrieve")  # cycle 1
    builder.add_conditional_edges("generate", route_after_generate)
    builder.add_conditional_edges(
        "reflect", make_route_after_reflect(max_generation_retries)  # cycle 2
    )

    return builder.compile(checkpointer=checkpointer)
