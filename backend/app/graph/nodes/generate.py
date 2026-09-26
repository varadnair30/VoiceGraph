"""Stage 1 node: generate — answer with citations from retrieved chunks.

Replaces Stage 0's `answer` node: same node contract (state -> partial
state), but now grounded in state["documents"] instead of the model's
parametric memory. Sources are numbered so the model can cite [1], [2]...
and those numbers map back to real files in the trace.
"""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.graph.state import AgentState

SYSTEM_PROMPT = (
    "You are VoiceGraph, a concise research assistant. Answer the question "
    "using ONLY the provided context chunks. Cite the chunk number(s) you "
    "used in square brackets, e.g. [1] or [2][3]. If the context does not "
    "contain the answer, say you don't have enough information — do not "
    "improvise. Answer in plain, speakable sentences — your answers will "
    "be read aloud."
)


def _format_context(state: AgentState) -> str:
    return "\n\n".join(
        f"[{i}] (source: {doc.metadata.get('source', 'unknown')})\n{doc.page_content}"
        for i, doc in enumerate(state["documents"], start=1)
    )


def make_generate_node(model: BaseChatModel):
    def generate(state: AgentState) -> dict:
        question = state["messages"][-1].content
        prompt = (
            f"Context chunks:\n{_format_context(state)}\n\n"
            f"Question: {question}"
        )
        response = model.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        return {"messages": [response]}

    return generate
