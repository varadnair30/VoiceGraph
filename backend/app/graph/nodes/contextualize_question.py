"""Stage 3 node: contextualize_question — start each turn with a standalone question.

Entry node of every turn. Two jobs, both "prepare this turn":

1. FOLLOW-UPS. "How does it avoid infinite loops?" is unsearchable — "it"
   means nothing to a vector store. With a checkpointer, earlier turns are
   in `messages`, so a cheap model (settings.grader_model) rewrites the
   latest question into a standalone one using the last few exchanges.
   First turn of a thread: no history, so no LLM call at all.

2. PER-TURN RESET. With a checkpointer, state outlives a single invoke.
   Without a reset, `search_query` would still hold LAST turn's rewrite
   (retrieve would search for the old question) and `retrieval_retries`
   would start with the retry budget already spent. Resetting here makes
   the graph enforce this itself — callers only ever send the new message.
   `documents` needs NO reset: retrieve runs unconditionally every turn and
   REPLACES it (no reducer). That's not an oversight — don't "fix" it.

Never writes to `messages`: with a checkpointer, anything there becomes
permanent conversation history. The rewrite lives in `question`.
"""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.graph.history import format_transcript, recent_history
from app.graph.state import AgentState

CONTEXTUALIZE_PROMPT = (
    "You are given a conversation and a follow-up question. Rewrite the "
    "follow-up as a standalone question that can be understood without the "
    "conversation: replace references like 'it', 'that' or 'the second one' "
    "with what they refer to. If the question is already standalone, return "
    "it unchanged. Do not answer it. Return only the question."
)


def make_contextualize_question_node(model: BaseChatModel, history_turns: int):
    def contextualize_question(state: AgentState) -> dict:
        *earlier, latest = state["messages"]
        question = latest.content
        history = recent_history(earlier, history_turns)
        if history:
            response = model.invoke(
                [
                    SystemMessage(content=CONTEXTUALIZE_PROMPT),
                    HumanMessage(
                        content=f"Conversation:\n{format_transcript(history)}\n\n"
                        f"Follow-up question: {question}"
                    ),
                ]
            )
            question = response.content.strip() or question
        return {"question": question, "search_query": question, "retrieval_retries": 0}

    return contextualize_question
