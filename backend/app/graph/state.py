"""AgentState — the single source of truth flowing through the graph.

Stage 0: `messages` — the conversation, merged via the add_messages reducer.
Stage 1: `documents` — chunks pulled by `retrieve`, consumed by `generate`
         (and graded by `grade_documents` in Stage 2). No reducer: each
         retrieval REPLACES the list — stale chunks must never leak into
         the next turn.
Stage 2: `search_query` — the query actually sent to the retriever.
         `transform_query` overwrites it on each retry, so every loop
         iteration's search is visible in the trace. No reducer (replace).
         `retrieval_retries` — how many times the query has been rewritten.
         Incremented ONLY by `transform_query`; the router after
         `grade_documents` compares it to the cap. No reducer (replace).
Stage 3: `question` — this turn's question made STANDALONE by
         `contextualize_question` ("how does it loop?" -> "how do conditional
         edges loop?"). Fixed for the whole turn, unlike `search_query`,
         which the retry loop rewrites. No reducer (replace).
         With a checkpointer, state now OUTLIVES a single invoke: every
         field persists per thread_id. `contextualize_question` therefore
         re-initializes question / search_query / retrieval_retries at the
         start of every turn — the graph enforces that, not the caller.
         `clarification` — the question to ask back when this turn's
         question has no identifiable subject ("what is it used for?" as
         an opener); empty when the question is clear. Written every turn
         by `contextualize_question`; the router sends a non-empty one to
         `clarify` instead of retrieval. No reducer (replace).
Stage 3b: `answer_critique` — why `reflect` rejected the current answer
         (which claim no chunk supports). Non-empty means "regenerate with
         this feedback"; cleared when an answer passes. No reducer (replace).
         `generation_retries` — how many times the answer was regenerated.
         Incremented ONLY by `generate` when it rewrites a rejected answer;
         the router after `reflect` compares it to the cap. Both are reset
         per turn by `contextualize_question`. No reducer (replace).
Stage 4: `web_search_approved` — the human's answer at the web-search gate
         (`propose_web_search`, an interrupt()). True only on explicit
         approval. Reset per turn by `contextualize_question`, so one
         approval never carries over to the next question. No reducer.
Stage 6: `small_talk` — this turn is thanks / "okay, got it" / a greeting:
         nothing to search. `clarification` then holds the short reply,
         and the turn takes the clarify path. Written every turn by
         `contextualize_question`. No reducer.
         `web_search_approved` can now also start True: a question that
         itself asks for the web ("...search the web for X") is the
         approval. The documents are still searched first.
         `sub_questions` — the separate parts of a compound question ("what
         if I fail the test, and what if I decline the offer?"), each
         searched on its own on the FIRST retrieval pass; empty for a single
         question. Written every turn by `contextualize_question`. No reducer.
Stage 8: `web_query` — what was actually typed into the web search: the
         question with organisations named in full, never personal details
         (web_search.py). Written by `web_search`; shown in the trace.
         `prefetched` — {"question", "graded": [{"document", "relevant"}]}:
         the search + grading `contextualize_question` ran IN PARALLEL with
         its own LLM call, on the user's words. Set only when the rewrite came
         back unchanged, so the first retrieve + grade reuse it instead of
         repeating it; grade_documents clears it. No reducer.

This file grows ONE field at a time as stages land, so its git history
tells the story of how the graph evolved.

Key concept — REDUCERS:
    `messages` is annotated with `add_messages`. Nodes return PARTIAL state
    (e.g. {"messages": [new_ai_message]}); LangGraph merges it into the
    existing state using the reducer. For messages that means "append"
    (with update-by-id semantics), not "overwrite". With a checkpointer,
    anything written to `messages` is PERMANENT conversation history — so
    only the user's questions and the final answers ever go there.
"""

from typing import Annotated, NotRequired

from langchain_core.documents import Document
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    documents: list[Document]
    # NotRequired: callers only send `messages`; these are written by the
    # graph itself (contextualize_question at the start of each turn).
    search_query: NotRequired[str]
    retrieval_retries: NotRequired[int]
    question: NotRequired[str]
    clarification: NotRequired[str]
    answer_critique: NotRequired[str]
    generation_retries: NotRequired[int]
    web_search_approved: NotRequired[bool]
    small_talk: NotRequired[bool]
    sub_questions: NotRequired[list[str]]
    prefetched: NotRequired[dict | None]
    web_query: NotRequired[str]
