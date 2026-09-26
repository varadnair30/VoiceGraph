"""AgentState — the single source of truth flowing through the graph.

Stage 0: `messages` — the conversation, merged via the add_messages reducer.
Stage 1: `documents` — chunks pulled by `retrieve`, consumed by `generate`
         (and graded by `grade_documents` in Stage 2). No reducer: each
         retrieval REPLACES the list — stale chunks must never leak into
         the next turn.
Stage 2: `search_query` — the query actually sent to the retriever. Starts
         as the user's question (written by `retrieve` on the first pass);
         `transform_query` overwrites it on each retry, so every loop
         iteration's search is visible in the trace. No reducer (replace).
         `retrieval_retries` — how many times the query has been rewritten.
         Incremented ONLY by `transform_query`; the router after
         `grade_documents` compares it to the cap. Absent until the first
         rewrite, so readers default it to 0. No reducer (replace).

This file grows ONE field at a time as stages land, so its git history
tells the story of how the graph evolved.

Key concept — REDUCERS:
    `messages` is annotated with `add_messages`. Nodes return PARTIAL state
    (e.g. {"messages": [new_ai_message]}); LangGraph merges it into the
    existing state using the reducer. For messages that means "append"
    (with update-by-id semantics), not "overwrite".
"""

from typing import Annotated, NotRequired

from langchain_core.documents import Document
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    documents: list[Document]
    # NotRequired: absent from the caller's input; search_query appears after
    # the first retrieve, retrieval_retries after the first rewrite.
    search_query: NotRequired[str]
    retrieval_retries: NotRequired[int]
