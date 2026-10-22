"""Stage 2 node: grade_documents — keep only chunks that help answer the question.

Vector search always returns k chunks, relevant or not; similarity is not
relevance. This node asks a cheap LLM (settings.grader_model) for a yes/no
verdict per chunk and FILTERS: downstream nodes never see irrelevant chunks.
An empty result is the signal the router uses to rewrite the query and loop.

What a chunk is graded AGAINST — the user's question, with the rewrite as a hint:
  The grader sees `question` (this turn's standalone question) and, after a
  rewrite, the `search_query` that retrieved the chunk. It judges the chunk
  against the QUESTION; the rewrite only hints at what the question means.
  Grading against the rewrite alone let QUERY DRIFT through: live, a fresh
  "what is it used for?" (nothing for "it" to refer to) was rewritten into
  "applications of agentic RAG", the grader approved agentic-RAG chunks for
  that rewrite, and the user got a confident answer to a question they never
  asked. Now a rewrite can't smuggle in a meaning the question doesn't
  support (drifted rewrites rejected 3/3 in live probes), while a rewrite
  that merely finds the documents' vocabulary ("going round and round
  forever" -> "infinite loops") still passes (3/3).

  NOT solved here: a vague question on the FIRST pass. Chunks are graded one
  at a time, so a chunk about checkpointers can itself supply the missing
  referent for "what is it used for?" (accepted 3/3). Prompt wording didn't
  fix that reliably; it needs an explicit "is this question answerable?"
  step before retrieval — a separate design decision.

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
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from app.graph.nodes.retrieve import RETRIEVED_FOR
from app.graph.state import AgentState

# (question, search_query, document) -> relevant?
Grader = Callable[[str, str, Document], bool]

# Strict on purpose: "same subject" is NOT relevance. A lenient grader
# (tried first) passed nearly every chunk of a single-topic corpus, which
# makes filtering — and the whole loop — a no-op.
# Stage 6: but TOO strict for practical questions. Live, "can I leave
# immediately if I get another job offer?" was searched 3 times; retrieval
# put the notice-period clauses in the top 4 every time, and the grader
# rejected all of them ("doesn't mention another job"). Rules the answer
# DEPENDS ON now count. Regression (Stage 2 corpus, 10 cases x 2 runs):
# off-corpus and same-subject-but-unanswered questions still get 0 chunks;
# "can the agent search the web on its own?" now finds the gate chunk (the
# strict prompt found none). One drifted rewrite of a vague opener ("what is
# it used for?") gets 1 chunk through — that question is stopped earlier,
# by contextualize_question's clarity gate, before any search.
# Stage 8 (eval set): "what is my monthly in-hand salary?" got 0 chunks — the
# gross-pay figure didn't count — and ended at the web-search offer, instead
# of "the documents state a gross of X, not an in-hand figure". Second example.
GRADER_PROMPT = (
    "You grade whether a retrieved document chunk is relevant to the USER'S "
    "QUESTION. It is relevant only if it contains information that directly "
    "helps answer that question. That includes a rule, condition or term the "
    "answer depends on, even when it doesn't use the question's words (e.g. a "
    "notice-period clause answers 'can I quit straight away?', and a gross-pay "
    "figure helps answer 'what is my in-hand salary?'). Being about the "
    "same general subject, or sharing words with it, is NOT enough. You may also "
    "see the search query "
    "that retrieved the chunk: a rewrite of the question. Treat it only as a "
    "hint about what the question means, and judge the chunk against the "
    "user's question itself. If the rewrite assumes a meaning the question "
    "doesn't support (e.g. the question says 'it' with nothing it could refer "
    "to), the chunk is NOT relevant. Give a one-sentence reason."
)


class DocumentGrade(BaseModel):
    """Relevance verdict for one retrieved chunk."""

    relevant: bool = Field(description="True if the chunk helps answer the user's question")
    reason: str = Field(description="One short sentence justifying the verdict")


def grading_messages(question: str, search_query: str, document: Document) -> list[BaseMessage]:
    """The rewrite is shown only when there is one (first pass: they're equal)."""
    searched_as = f"Searched as: {search_query}\n" if search_query != question else ""
    return [
        SystemMessage(content=GRADER_PROMPT),
        HumanMessage(
            content=f"User's question: {question}\n{searched_as}\n"
            f"Document chunk:\n{document.page_content}"
        ),
    ]


def make_llm_grader(model: BaseChatModel) -> Grader:
    """Production grader: structured output, so the verdict is a real bool
    (no parsing "yes"/"Yes."/"YES") and the reason lands in the trace."""
    structured = model.with_structured_output(DocumentGrade)

    def grade(question: str, search_query: str, document: Document) -> bool:
        return structured.invoke(grading_messages(question, search_query, document)).relevant

    return grade


# question -> [{"document", "relevant"}] — a search + grading run ahead of time
Speculation = Callable[[str], list[dict]]


def make_speculative_search(retriever, grader: Grader) -> Speculation:
    """Search + grade a question exactly as retrieve + grade_documents would on
    the first pass — run by contextualize_question while its LLM call is out."""
    grade_many = RunnableLambda(lambda args: grader(*args), name="grade_document")

    def speculate(question: str) -> list[dict]:
        documents = retriever.invoke(question)
        verdicts = grade_many.batch([(question, question, doc) for doc in documents]) if documents else []
        return [{"document": doc, "relevant": ok} for doc, ok in zip(documents, verdicts)]

    return speculate


def untagged(document: Document) -> Document:
    if RETRIEVED_FOR not in document.metadata:
        return document
    metadata = {k: v for k, v in document.metadata.items() if k != RETRIEVED_FOR}
    return document.model_copy(update={"metadata": metadata})


def make_grade_documents_node(grader: Grader):
    # RunnableLambda.batch runs the calls concurrently, returns verdicts in
    # input order, and keeps each call nested under this node in LangSmith.
    def grade_one(args: tuple[str, str, Document]) -> bool:
        return grader(*args)

    grade_many = RunnableLambda(grade_one, name="grade_document")

    def grade_documents(state: AgentState) -> dict:
        question, query = state["question"], state["search_query"]
        documents = state["documents"]
        prefetched = state.get("prefetched")
        if (
            prefetched
            and prefetched["question"] == question == query
            and documents == [g["document"] for g in prefetched["graded"]]
        ):
            # Already graded, on this exact question, while the rewrite ran.
            return {"documents": [g["document"] for g in prefetched["graded"] if g["relevant"]], "prefetched": None}
        # A chunk found by parts of a compound question is judged against
        # those parts (retrieve tags it) and kept if any says relevant; the
        # tag is dropped afterwards.
        jobs, owners = [], []
        for index, doc in enumerate(documents):
            for part in doc.metadata.get(RETRIEVED_FOR) or []:
                jobs.append((part, part, doc))
                owners.append(index)
            if not doc.metadata.get(RETRIEVED_FOR):
                jobs.append((question, query, doc))
                owners.append(index)
        verdicts = grade_many.batch(jobs) if jobs else []
        relevant = {index for index, ok in zip(owners, verdicts) if ok}
        kept = [untagged(doc) for index, doc in enumerate(documents) if index in relevant]
        return {"documents": kept, "prefetched": None}

    return grade_documents
