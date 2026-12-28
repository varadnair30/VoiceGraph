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

Stage 6, on a real offer letter, two kinds of false rejection — each costing
a gpt-4o regeneration and a spoken "I couldn't fully verify that":
  - an honest GAP — "the letter doesn't say what happens if you don't
    accept it" — rejected as an "unsupported claim", in a critique that
    itself agreed the chunks say nothing about it;
  - "incomplete" / "lacks clarity" — not a grounding problem at all. Worse,
    the regeneration then tried to fill the gap and invented a claim.
A prompt rule alone didn't stop either (probe: still rejected 2/2 runs),
and making the critic LIST every problem made it nitpick good answers
(7/11, down from 9/11). What works: the critic still writes its critique
and verdict, and also QUOTES the claims it objects to. A rejection is
OVERRULED in code when nothing it quotes is a real claim — every quote only
says the chunks lack something (ABSENCE), or there is no quote at all (a
completeness gripe). The guard can only turn a rejection into a pass, never
the reverse, so the Stage 3b behaviour on good answers is untouched.
Invented totals stay caught ("the maximum CTC could be ..." — a sum no
chunk states).
"""

import re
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
    "answering a different question counts as NOT grounded. Totals, "
    "differences or other calculations the chunks don't state themselves "
    "are unsupported. Judge only against the chunks, not your own knowledge. "
    "An answer that says the chunks don't contain enough information makes no "
    "unsupported claims, so it is grounded; likewise, saying the chunks don't "
    "cover some part of the question is not an unsupported claim — unless a "
    "chunk does cover it. Never reject an answer for being incomplete or "
    "unclear. If it is not grounded, the critique must name each unsupported "
    "or mis-cited claim and what the chunks actually say, and "
    "`unsupported_claims` must quote each of those claims from the answer."
)


class Reflection(BaseModel):
    """Critique BEFORE verdict: the model lists problems first and then
    decides, rather than deciding and back-filling a justification."""

    critique: str = Field(
        description="Each unsupported or mis-cited claim and what the chunks actually say; "
        "empty if there are none"
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Each unsupported, mis-cited or off-question claim, quoted from the answer; empty if none",
    )
    grounded: bool = Field(description="True if every claim is supported and correctly cited")


# (question, documents, answer) -> Reflection
Critic = Callable[[str, list[Document], str], Reflection]


# A claim that only says the chunks lack something ("the letter doesn't say
# what happens if...", "I don't have enough information to...") is never a
# grounding failure — see the Stage 6 note above. Both apostrophes: gpt-6-luna
# writes "doesn’t", gpt-4o wrote "doesn't".
ABSENCE = re.compile(
    r"\b(?:does|do|did)(?:n['’]t| not)\s+(?:\w+ly\s+)?"  # "doesn't (explicitly) say"
    r"(?:say|specify|mention|state|cover|provide|separate|explain|address|detail|define|clarify|use)\b"
    r"|\bnot (?:\w+ly )?(?:specified|mentioned|stated|covered|provided|detailed|defined|used)\b"
    r"|\b(?:enough|insufficient|no) information\b"
    r"|\bcan(?:['’]t|not) (?:say|tell|determine|confirm)\b",
    re.IGNORECASE,
)


def overrule_false_rejection(verdict: Reflection) -> Reflection:
    """GUARD (Stage 6): a rejection that quotes no real claim is a pass."""
    if verdict.grounded:
        return verdict
    real = [claim for claim in verdict.unsupported_claims if claim.strip() and not ABSENCE.search(claim)]
    if real:
        return verdict
    return Reflection(critique="", unsupported_claims=[], grounded=True)


def make_llm_critic(model: BaseChatModel) -> Critic:
    structured = model.with_structured_output(Reflection)

    def critique(question: str, documents: list[Document], answer: str) -> Reflection:
        verdict = structured.invoke(
            [
                SystemMessage(content=CRITIC_PROMPT),
                HumanMessage(
                    content=f"Context chunks:\n{format_context(documents)}\n\n"
                    f"Question: {question}\n\nAnswer to check:\n{answer}"
                ),
            ]
        )
        return overrule_false_rejection(verdict)

    return critique


def make_reflect_node(critic: Critic):
    def reflect(state: AgentState) -> dict:
        answer = state["messages"][-1].content
        verdict = critic(state["question"], state["documents"], answer)
        if verdict.grounded:
            return {"answer_critique": ""}
        return {"answer_critique": verdict.critique.strip() or "The answer is not supported by the chunks."}

    return reflect
