"""Stage 2 node: transform_query — rewrite a search query that found nothing.

Runs only when `grade_documents` kept zero chunks and retries remain. The
user's words are often not the documents' words ("that thing where the
graph decides where to go next" vs "conditional edge"), so a cheap model
(settings.grader_model) rewrites the query into likely document vocabulary,
and the graph loops back to `retrieve` — this edge is the CYCLE.

Two prompt lessons from live runs:
  - The rewriter must know what the knowledge base is ABOUT. Without it,
    "going round and round forever" became "energy dissipation in
    rotational systems". The description is read on EVERY rewrite from a
    provider (Stage 5b: app/rag/corpus.py builds it from the documents), so
    a document uploaded mid-conversation steers the very next rewrite.
  - It must describe what to LOOK FOR, not guess the answer — otherwise
    "capital of Australia?" became "Canberra ...", smuggling the model's
    own knowledge into the search (and into what the grader grades against).

This is the ONLY place `retrieval_retries` is incremented, so the counter
means exactly "number of rewrites" and the cap can't be bypassed.
"""

from collections.abc import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.graph.state import AgentState

REWRITE_PROMPT = (
    "You improve search queries for a vector database of documents about: "
    "{corpus_description}. Interpret the question in that domain. "
    "The previous search query retrieved nothing relevant to the user's "
    "question. Write ONE better query: name the concept the user most likely "
    "means using precise technical terms, and include a close synonym or "
    "alternative phrasing. Do not repeat the previous query. Never include "
    "names, numbers or facts that are not in the user's question — describe "
    "WHAT to look for, never what you think the answer is (for 'who wrote "
    "Hamlet?' write 'author of the play Hamlet', not 'Shakespeare Hamlet'). "
    "Return only the query text — no quotes, no explanation."
)


def make_transform_query_node(model: BaseChatModel, corpus_description: str | Callable[[], str]):
    describe = corpus_description if callable(corpus_description) else (lambda: corpus_description)

    def transform_query(state: AgentState) -> dict:
        question = state["question"]  # standalone (Stage 3), so follow-ups make sense
        previous = state["search_query"]
        response = model.invoke(
            [
                SystemMessage(content=REWRITE_PROMPT.format(corpus_description=describe())),
                HumanMessage(
                    content=f"User's question: {question}\nPrevious search query: {previous}"
                ),
            ]
        )
        rewritten = response.content.strip().strip('"') or previous
        return {
            "search_query": rewritten,
            "retrieval_retries": state["retrieval_retries"] + 1,
        }

    return transform_query
