"""Graph wiring — Stage 0: a single node between START and END.

    START ──► answer ──► END

`build_graph(model=...)` accepts an optional chat model so tests can inject
a fake. Later stages add nodes/edges here and swap in the checkpointer
(Stage 3) — this file is the graph's "diff history".
"""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.graph.nodes.answer import make_answer_node
from app.graph.state import AgentState


def build_graph(model: BaseChatModel | None = None):
    model = model or ChatOpenAI(model=settings.generation_model, temperature=0)

    builder = StateGraph(AgentState)
    builder.add_node("answer", make_answer_node(model))
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)

    return builder.compile()
