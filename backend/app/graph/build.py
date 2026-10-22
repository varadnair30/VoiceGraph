"""Graph wiring — Stage 4: agentic RAG with memory, reflection and a human gate.

    START ──► contextualize_question ─┬─(unclear)─► clarify ──► END
                                      │
                                      └─(clear)──► retrieve ──► grade_documents ─┬─(relevant chunks)─────────────► generate
                                                      ▲                          ├─(none relevant, cap hit)──────► propose_web_search*
                                                      │                          └─(none relevant, retries left)─► transform_query
                                                      │                                                                  │
                                                      └──────────────────────────────────────────────────────────────────┘
                                                                               (CYCLE 1: retrieval)

    propose_web_search ──⏸ interrupt() ── human answers via Command(resume=...) ──┬─(approved)─► web_search ──► generate
                                                                                   └─(rejected)─► generate (no documents: refusal)

    generate ─┬─(no documents: honest refusal)──► END
              └─(documents)──► reflect ─┬─(grounded, or regeneration cap hit)──► END
                    ▲                   │
                    └───────────────────┘  (not grounded, retries left)  (CYCLE 2: generation)

    * Only when a `searcher` is configured (chat.py: TAVILY_API_KEY set).
      Without one, the cap-hit branch goes straight to generate's honest
      refusal, as in Stage 2.
      Stage 6: a question that itself asks for the web ("…check it over the
      web?") is pre-approved. With relevant chunks it goes grade_documents ──►
      web_search (documents + web results, documents preferred) ──► generate;
      with none, the gate passes straight through to web_search.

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

Stage 4 adds a HUMAN GATE. When the retrieval cap is hit and a web
`searcher` is configured, the graph doesn't refuse straight away: it
proposes a web search and pauses on interrupt() until a human answers with
Command(resume=True/False) — possibly from another process, because the
pause is stored in the checkpointer. Approved: web results (sources
"web: <url>") go to generate and through reflect like any chunks. Rejected:
the honest refusal. interrupt() needs a checkpointer, so a searcher without
one is rejected at build time rather than failing mid-conversation.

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
  - `corpus_description` (() -> str) is what transform_query rewrites INTO;
    default: CorpusStore().current — built from the documents at ingestion,
    read at runtime, overridden by CORPUS_DESCRIPTION.
  - `searcher` (query -> list[Document]) enables the web-search gate; None
    (the default) keeps Stage 2's refusal at the retrieval cap.
  - `speculative_search` (default on): search + grade a plain follow-up while
    its rewrite runs, reused when the rewrite comes back unchanged (Stage 8).
  - `web_query_writer` (question -> web query) overrides the LLM step that
    names organisations in full and keeps personal details out (Stage 8).
"""

from collections.abc import Callable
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
from app.graph.nodes.grade_documents import (
    Grader,
    make_grade_documents_node,
    make_llm_grader,
    make_speculative_search,
)
from app.graph.nodes.propose_web_search import propose_web_search
from app.graph.nodes.reflect import Critic, make_llm_critic, make_reflect_node
from app.graph.nodes.retrieve import make_retrieve_node
from app.graph.nodes.transform_query import make_transform_query_node
from app.graph.nodes.web_search import Searcher, WebQueryWriter, make_llm_web_query, make_web_search_node
from app.graph.state import AgentState
from app.rag.corpus import CorpusStore
from app.rag.ingest import document_names
from app.rag.retriever import get_retriever


def route_after_contextualize(state: AgentState) -> Literal["clarify", "retrieve"]:
    return "clarify" if state["clarification"] else "retrieve"


def make_route_after_grading(max_retries: int, web_gate: bool):
    def route_after_grading(
        state: AgentState,
    ) -> Literal["generate", "transform_query", "propose_web_search", "web_search"]:
        if state["documents"]:
            # Stage 6: the user asked for the web in this very question, and
            # their documents have something too — answer from BOTH (documents
            # preferred). Live: "nothing here about working policies, right? Can
            # you check it over the web?" got the documents' "not enough
            # information", because only an EMPTY result ever reached the web.
            if web_gate and state.get("web_search_approved"):
                return "web_search"
            return "generate"
        if web_gate and state.get("web_search_approved"):
            # Asked for the web and the documents had nothing: one look at the
            # documents is enough — rephrasing them twice more only delays it.
            return "propose_web_search"  # pre-approved: passes straight through
        if state["retrieval_retries"] < max_retries:
            return "transform_query"
        # Cap hit: ask a human about the web — or, with no searcher
        # configured, go straight to the honest refusal (empty documents).
        return "propose_web_search" if web_gate else "generate"

    return route_after_grading


def route_after_gate(state: AgentState) -> Literal["web_search", "generate"]:
    return "web_search" if state["web_search_approved"] else "generate"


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
    searcher: Searcher | None = None,
    corpus_description: Callable[[], str] | None = None,
    speculative_search: bool = True,
    web_query_writer: WebQueryWriter | None = None,
):
    web_gate = searcher is not None
    if web_gate and checkpointer is None:
        raise ValueError(
            "The web-search gate pauses on interrupt(), which needs a checkpointer: "
            "pass checkpointer=... (e.g. InMemorySaver() or SqliteSaver) with searcher=..."
        )
    model = model or ChatOpenAI(model=settings.generation_model, temperature=0)
    grader_model = grader_model or ChatOpenAI(model=settings.grader_model, temperature=0)
    grader = grader or make_llm_grader(grader_model)
    contextualizer = contextualizer or make_llm_contextualizer(grader_model, document_names)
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
        make_contextualize_question_node(
            contextualizer, history_turns, make_speculative_search(retriever, grader) if speculative_search else None
        ),
    )
    builder.add_node("clarify", clarify)
    builder.add_node("retrieve", make_retrieve_node(retriever))
    builder.add_node("grade_documents", make_grade_documents_node(grader))
    builder.add_node(
        "transform_query",
        make_transform_query_node(grader_model, corpus_description or CorpusStore().current),
    )
    builder.add_node("generate", make_generate_node(model))
    builder.add_node("reflect", make_reflect_node(critic))
    if web_gate:
        builder.add_node("propose_web_search", propose_web_search)
        writer = web_query_writer or make_llm_web_query(
            grader_model, document_names, corpus_description or CorpusStore().current
        )
        builder.add_node("web_search", make_web_search_node(searcher, writer))

    builder.add_edge(START, "contextualize_question")
    builder.add_conditional_edges("contextualize_question", route_after_contextualize)
    builder.add_edge("clarify", END)
    builder.add_edge("retrieve", "grade_documents")
    # Explicit targets: without a searcher, propose_web_search doesn't exist,
    # and LangGraph would reject the router's Literal naming it.
    grading_targets = ["generate", "transform_query"]
    if web_gate:
        grading_targets += ["propose_web_search", "web_search"]  # web_search: asked for in the question
    builder.add_conditional_edges(
        "grade_documents",
        make_route_after_grading(max_retrieval_retries, web_gate),
        grading_targets,
    )
    builder.add_edge("transform_query", "retrieve")  # cycle 1
    if web_gate:
        builder.add_conditional_edges("propose_web_search", route_after_gate)
        builder.add_edge("web_search", "generate")  # NOT back to grading: cap is spent
    builder.add_conditional_edges("generate", route_after_generate)
    builder.add_conditional_edges(
        "reflect", make_route_after_reflect(max_generation_retries)  # cycle 2
    )

    return builder.compile(checkpointer=checkpointer)
