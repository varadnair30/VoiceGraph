"""Stage 3 node: contextualize_question — start each turn with a clear, standalone question.

Entry node of every turn. Three jobs, all "prepare this turn":

1. FOLLOW-UPS. "How does it avoid infinite loops?" is unsearchable — "it"
   means nothing to a vector store. With a checkpointer, earlier turns are
   in `messages`, so a cheap model (settings.grader_model) rewrites the
   latest question into a standalone one using the last few exchanges.

2. CLARITY GATE. Some questions have no identifiable subject at all: "what
   is it used for?" as a conversation opener. Retrieval then lets a chunk
   supply its own answer to "what is it?" and the user hears a confident
   answer to a question they never asked — the worst failure for a voice
   product. The same model call therefore first decides whether the
   question is CLEAR; if not, `clarification` holds a question to ask back
   and the router sends the turn to `clarify` (no retrieval at all).
   Cost control: follow-up turns already make this call, so the check is
   free there. First turns only make it when a cheap word-list heuristic
   (`might_be_vague`) spots a reference like "it"/"that"/"they"; clear
   openers still make NO LLM call. Heuristic false positives ("a node THAT
   routes") just cost one call — the model passes them through.

3. PER-TURN RESET. With a checkpointer, state outlives a single invoke.
   Without a reset, `search_query` would still hold LAST turn's rewrite
   and `retrieval_retries` would start with the budget already spent. The
   same goes for Stage 3b's `generation_retries` and `answer_critique` — a
   leftover critique would make generate "correct" an answer from last turn.
   `documents` needs NO reset here: retrieve runs on every answering turn
   and REPLACES it (the clarify node clears it on the other path).

Never writes to `messages`: with a checkpointer, anything there becomes
permanent conversation history. The rewrite lives in `question`.

Prompt lessons from live probes (gpt-4o-mini, 10 cases, 2 runs each):
  - Mentioning the knowledge base's topic made the model INVENT a subject
    ("what is it used for?" -> "What is LangGraph used for?"): 5/10.
  - Deciding clarity BEFORE writing the rewrite (field order in the schema)
    and "never guess a subject" fixed that: 8/10, stable. The 2 misses are
    on the cautious side — "what stops it from going round and round
    forever?" as a FIRST message gets "what do you mean by 'it'?" rather
    than a guess. Accepted trade-off: asking back beats a wrong answer.
"""

import re
from typing import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.graph.history import format_transcript, recent_history
from app.graph.state import AgentState

# References that are meaningless without context. A cheap pre-filter only:
# a match means "ask the model", not "unclear".
VAGUE_REFERENCE = re.compile(
    r"\b(it|its|this|that|these|those|they|them|the other one|the thing)\b", re.IGNORECASE
)

CONTEXTUALIZE_PROMPT = (
    "You prepare a user's question for a document search.\n"
    "1. First decide whether it is clear what the question asks about. It is NOT "
    "clear when its subject can't be identified from the question itself or the "
    "earlier conversation — e.g. 'how does it work?' as the first message, or "
    "'which one is better?' when nothing was compared. Never guess a subject the "
    "user didn't mention. A pronoun is fine when the rest of the question makes "
    "the subject clear (e.g. 'why does it keep retrying the search?').\n"
    "2. If it is not clear, write one short, friendly question asking what they "
    "mean, suitable to be read aloud.\n"
    "3. If it is clear, rewrite it so it stands alone: replace references like "
    "'it', 'that' or 'the second one' with what they refer to in the "
    "conversation. If it already stands alone, keep it unchanged. Do not answer it."
)

FALLBACK_CLARIFICATION = "Could you tell me a bit more about what you're asking?"


class Contextualized(BaseModel):
    """Field ORDER matters: the model commits to is_clear before it writes a
    rewrite, so it can't talk itself into a subject first."""

    is_clear: bool = Field(
        description="False if you cannot tell what the question is about without guessing"
    )
    clarifying_question: str = Field(
        default="", description="If not clear: one short question asking what the user means"
    )
    question: str = Field(
        default="",
        description="If clear: the question rewritten to stand alone (unchanged if it already does)",
    )


# (question, recent history) -> Contextualized
Contextualizer = Callable[[str, list[BaseMessage]], Contextualized]


def might_be_vague(question: str) -> bool:
    return bool(VAGUE_REFERENCE.search(question))


def make_llm_contextualizer(model: BaseChatModel) -> Contextualizer:
    structured = model.with_structured_output(Contextualized)

    def contextualize(question: str, history: list[BaseMessage]) -> Contextualized:
        conversation = (
            f"Conversation:\n{format_transcript(history)}"
            if history
            else "Conversation: (none — this is the first message)"
        )
        return structured.invoke(
            [
                SystemMessage(content=CONTEXTUALIZE_PROMPT),
                HumanMessage(content=f"{conversation}\n\nQuestion: {question}"),
            ]
        )

    return contextualize


def make_contextualize_question_node(contextualizer: Contextualizer, history_turns: int):
    def contextualize_question(state: AgentState) -> dict:
        *earlier, latest = state["messages"]
        question = latest.content
        history = recent_history(earlier, history_turns)
        clarification = ""
        if history or might_be_vague(question):
            result = contextualizer(question, history)
            if result.is_clear:
                question = result.question.strip() or question
            else:
                clarification = result.clarifying_question.strip() or FALLBACK_CLARIFICATION
        return {
            "question": question,
            "search_query": question,
            "retrieval_retries": 0,
            "clarification": clarification,
            "answer_critique": "",
            "generation_retries": 0,
            "web_search_approved": False,
        }

    return contextualize_question
