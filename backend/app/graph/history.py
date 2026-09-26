"""Conversation-history windowing shared by nodes that read earlier turns.

With a checkpointer, `messages` holds the WHOLE conversation of a thread.
Nodes only send the last few exchanges to the LLM, so prompt size (cost,
latency) stays flat however long the conversation gets.
"""

from langchain_core.messages import BaseMessage


def recent_history(messages: list[BaseMessage], turns: int) -> list[BaseMessage]:
    """The last `turns` exchanges of `messages`, cut at a human message so
    no answer appears without its question."""
    if turns <= 0:
        return []
    human_positions = [i for i, message in enumerate(messages) if message.type == "human"]
    if len(human_positions) <= turns:
        return list(messages)
    return list(messages[human_positions[-turns]:])


def format_transcript(messages: list[BaseMessage]) -> str:
    """Plain-text transcript, for prompts that ask a model to REASON ABOUT
    the conversation rather than continue it."""
    speaker = {"human": "User", "ai": "Assistant"}
    return "\n".join(f"{speaker.get(m.type, m.type)}: {m.content}" for m in messages)
