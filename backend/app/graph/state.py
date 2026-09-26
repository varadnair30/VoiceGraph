"""AgentState — the single source of truth flowing through the graph.

Stage 0: `messages` — the conversation, merged via the add_messages reducer.
Stage 1: `documents` — chunks pulled by `retrieve`, consumed by `generate`
         (and graded by `grade_documents` in Stage 2). No reducer: each
         retrieval REPLACES the list — stale chunks must never leak into
         the next turn.

This file grows ONE field at a time as stages land, so its git history
tells the story of how the graph evolved.

Key concept — REDUCERS:
    `messages` is annotated with `add_messages`. Nodes return PARTIAL state
    (e.g. {"messages": [new_ai_message]}); LangGraph merges it into the
    existing state using the reducer. For messages that means "append"
    (with update-by-id semantics), not "overwrite".
"""

from typing import Annotated

from langchain_core.documents import Document
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    documents: list[Document]
