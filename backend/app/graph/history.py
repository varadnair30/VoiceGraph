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


def split_current_turn(messages: list[BaseMessage]) -> tuple[list[BaseMessage], list[BaseMessage]]:
    """(earlier conversation, this turn) — this turn starts at the LAST human
    message. Mid-turn the tail can hold more than the question (e.g. a draft
    answer that reflect sent back), so "everything but the last message" is
    not the same thing as "earlier conversation"."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].type == "human":
            return list(messages[:i]), list(messages[i:])
    return [], list(messages)


def format_transcript(messages: list[BaseMessage]) -> str:
    """Plain-text transcript, for prompts that ask a model to REASON ABOUT
    the conversation rather than continue it."""
    speaker = {"human": "User", "ai": "Assistant"}
    return "\n".join(f"{speaker.get(m.type, m.type)}: {m.content}" for m in messages)
