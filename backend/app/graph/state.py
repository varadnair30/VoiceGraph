"""AgentState — the single source of truth flowing through the graph.

Stage 0: just the conversation. This grows ONE field at a time as stages
land (documents, retry counts, web-search proposals, timings...), so the
file's git history literally tells the story of how the graph evolved.

Key concept — REDUCERS:
    `messages` is annotated with `add_messages`. Nodes return PARTIAL state
    (e.g. {"messages": [new_ai_message]}); LangGraph merges it into the
    existing state using the reducer. For messages that means "append"
    (with update-by-id semantics), not "overwrite".
"""

from typing import Annotated

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
