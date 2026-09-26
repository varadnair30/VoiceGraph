"""Stage 2 node: grade_documents — keep only chunks relevant to the search query.

Vector search always returns k chunks, relevant or not; similarity is not
relevance. This node asks a cheap LLM (settings.grader_model) for a yes/no
verdict per chunk and FILTERS: downstream nodes never see irrelevant chunks.
An empty result is the signal the router uses to rewrite the query and loop.

Design choice — one grading call PER DOCUMENT, run concurrently:
  + Latency ≈ one LLM call, not k — the voice budget is ~1–2s per turn.
  + Independent verdicts: each chunk is judged alone, so there's no risk of
    a batched answer misaligning grades with chunks, and one chunk's text
    can't sway another's verdict.
  + Each verdict has its own `reason`, so LangSmith traces explain every
    kept/dropped chunk.
  - Costs more tokens than one batched call (instructions + query repeated
    k times). With gpt-4o-mini and k=4 that's fractions of a cent per turn.
"""

from typing import Callable

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from app.graph.state import AgentState

Grader = Callable[[str, Document], bool]

# Strict on purpose: "same subject" is NOT relevance. A lenient grader
# (tried first) passed nearly every chunk of a single-topic corpus, which
# makes filtering — and the whole loop — a no-op.
GRADER_PROMPT = (
    "You grade whether a retrieved document chunk is relevant to a search "
    "query. It is relevant only if it contains information that directly "
    "helps answer the query. Being about the same general subject, or "
    "sharing words with the query, is NOT enough. Give a one-sentence reason."
)


class DocumentGrade(BaseModel):
    """Relevance verdict for one retrieved chunk."""

    relevant: bool = Field(description="True if the chunk helps answer the query")
    reason: str = Field(description="One short sentence justifying the verdict")


def make_llm_grader(model: BaseChatModel) -> Grader:
    """Production grader: structured output, so the verdict is a real bool
    (no parsing "yes"/"Yes."/"YES") and the reason lands in the trace."""
    structured = model.with_structured_output(DocumentGrade)

    def grade(query: str, document: Document) -> bool:
        verdict = structured.invoke(
            [
                SystemMessage(content=GRADER_PROMPT),
                HumanMessage(
                    content=f"Search query: {query}\n\nDocument chunk:\n{document.page_content}"
                ),
            ]
        )
        return verdict.relevant

    return grade


def make_grade_documents_node(grader: Grader):
    # RunnableLambda.batch runs the calls concurrently, returns verdicts in
    # input order, and keeps each call nested under this node in LangSmith.
    def grade_one(pair: tuple[str, Document]) -> bool:
        return grader(*pair)

    grade_many = RunnableLambda(grade_one, name="grade_document")

    def grade_documents(state: AgentState) -> dict:
        query = state["search_query"]
        documents = state["documents"]
        verdicts = grade_many.batch([(query, doc) for doc in documents]) if documents else []
        return {"documents": [doc for doc, ok in zip(documents, verdicts) if ok]}

    return grade_documents
