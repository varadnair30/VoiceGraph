"""Stage 0 tests — fully offline: a fake chat model is injected, so no
OpenAI key or network is needed (same discipline as PatchPilot's tests).
"""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from app.graph.build import build_graph


def make_graph(reply: str = "Hello from the graph"):
    fake = GenericFakeChatModel(messages=iter([AIMessage(content=reply)]))
    return build_graph(model=fake)


def test_graph_returns_ai_message_as_last_message():
    graph = make_graph()
    result = graph.invoke({"messages": [HumanMessage(content="Hi there")]})

    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert last.content == "Hello from the graph"


def test_add_messages_reducer_appends_instead_of_overwriting():
    """The input human message must still be in the final state — proof the
    reducer MERGED the node's partial state rather than replacing it."""
    graph = make_graph()
    result = graph.invoke({"messages": [HumanMessage(content="Hi there")]})

    assert len(result["messages"]) == 2
    assert isinstance(result["messages"][0], HumanMessage)
    assert isinstance(result["messages"][1], AIMessage)
