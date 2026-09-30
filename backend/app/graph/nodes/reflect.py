"""Stage 3b node: reflect — check the answer is grounded before it's spoken.

Stage 2 made RETRIEVAL self-correcting; this makes GENERATION self-correcting
(the Self-RAG pattern). Even with good chunks, the answer model can add a
claim no chunk supports, cite [2] for something only [1] says, or answer a
neighbouring question. A cheap critic (settings.grader_model) reads the
question, the numbered chunks and the answer, and returns a verdict:

  - grounded      -> clear `answer_critique`; the router ends the turn.
  - not grounded  -> `answer_critique` says WHAT is wrong (which claim, which
                     chunk); the router sends the turn back to `generate`,
                     which rewrites the answer USING that critique.

Feedback, not repetition: generate runs at temperature=0, so re-running the
same prompt would reproduce the same answer and the cycle would be a no-op.
The critique in the prompt is the only thing that can change the outcome.

This node never touches the counter. `generation_retries` is incremented by
`generate` when it actually regenerates — same discipline as Stage 2, where
`transform_query` (the node doing the retry) counts rewrites. So the counter
always means "regenerations performed" and can never read "2/1".

Refusals are never critiqued: with no documents, generate says it doesn't
have enough information, and the router skips this node entirely. Critiquing
a refusal wastes a call and could pressure the next attempt into improvising.

Live probe (gpt-4o-mini, real chunks, 6 hand-built answers, 2 runs): 6/6
both runs with this prompt. Rejected: an invented claim ("compiled to native
code, ten times faster"), a correct claim cited to the wrong chunk, and an
answer to a different question. Passed: a faithful answer, a loose but
faithful PARAPHRASE (guards against an over-strict critic that would burn
gpt-4o regenerations on good answers), and a refusal. Each rejection's
critique named the offending claim — exactly what generate needs to fix it.
"""

from typing import Callable

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.graph.nodes.generate import format_context
from app.graph.state import AgentState

CRITIC_PROMPT = (
    "You check whether an answer is grounded in numbered context chunks. "
    "Every factual claim in the answer must be supported by the chunks; "
    "citations like [1] must point to a chunk that actually says what is "
    "claimed; and the answer must address the question that was asked — "
    "answering a different question counts as NOT grounded. Judge only "
    "against the chunks, not your own knowledge. An answer that says the "
    "chunks don't contain enough information makes no unsupported claims, "
    "so it is grounded. If it is not grounded, the critique must name each "
    "unsupported or mis-cited claim and what the chunks actually say."
)


class Reflection(BaseModel):
    """Critique BEFORE verdict: the model lists problems first and then
    decides, rather than deciding and back-filling a justification."""

    critique: str = Field(
        description="Each unsupported or mis-cited claim and what the chunks actually say; "
        "empty if there are none"
    )
    grounded: bool = Field(description="True if every claim is supported and correctly cited")


# (question, documents, answer) -> Reflection
Critic = Callable[[str, list[Document], str], Reflection]


def make_llm_critic(model: BaseChatModel) -> Critic:
    structured = model.with_structured_output(Reflection)

    def critique(question: str, documents: list[Document], answer: str) -> Reflection:
        return structured.invoke(
            [
                SystemMessage(content=CRITIC_PROMPT),
                HumanMessage(
                    content=f"Context chunks:\n{format_context(documents)}\n\n"
                    f"Question: {question}\n\nAnswer to check:\n{answer}"
                ),
            ]
        )

    return critique


def make_reflect_node(critic: Critic):
    def reflect(state: AgentState) -> dict:
        answer = state["messages"][-1].content
        verdict = critic(state["question"], state["documents"], answer)
        if verdict.grounded:
            return {"answer_critique": ""}
        return {"answer_critique": verdict.critique.strip() or "The answer is not supported by the chunks."}

    return reflect
