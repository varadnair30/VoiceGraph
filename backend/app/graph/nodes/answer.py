"""Stage 0 node: answer — the entire graph, for now.

Node signature (the one rule every node follows):
    state (AgentState)  ->  partial state (dict)

The node is built by a FACTORY (`make_answer_node`) so tests can inject a
fake model and production injects ChatOpenAI — no monkeypatching needed.
"""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage

from app.graph.state import AgentState

SYSTEM_PROMPT = (
    "You are VoiceGraph, a concise research assistant. "
    "Answer in plain, speakable sentences — your answers will be read aloud."
)


def make_answer_node(model: BaseChatModel):
    def answer(state: AgentState) -> dict:
        response = model.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        )
        return {"messages": [response]}

    return answer
