"""Stage 1 node: generate — answer with citations from retrieved chunks.

Replaces Stage 0's `answer` node: same node contract (state -> partial
state), but now grounded in state["documents"] instead of the model's
parametric memory. Sources are numbered so the model can cite [1], [2]...
and those numbers map back to real files in the trace.

Stage 3 gave the model the last few exchanges, for tone and continuity.
Stage 6 took them away again: live, after an odd answer about plants,
"What is the capital of Australia?" (correctly rewritten, web results all
about Canberra) was answered "the context doesn't mention any plants in a
policy document..." — the previous turn, dragged into this one. Replayed
through the graph: 3/3 with history, 0/3 without; a prompt rule ("answer
only the current question") still leaked 2/3. The question generate
answers is already STANDALONE (contextualize_question resolved it with the
history), so the history added nothing the answer needs.

It answers `state["question"]` — the STANDALONE question from
contextualize_question — not the raw follow-up. Live run: given "what is
it used for?" + history, the model re-resolved "it" differently from
contextualize, so retrieval searched one topic and the answer covered
another. One resolution, used by both retrieval and generation.

Stage 3b: when `reflect` rejected the previous answer, `answer_critique` is
set and this node REGENERATES: the prompt carries the rejected answer plus
the critique, and asks for a corrected version (a bare retry at
temperature=0 would just reproduce the same answer). Two details:
  - It increments `generation_retries` — the node doing the retry counts it.
  - The new answer REUSES the rejected message's id. add_messages updates
    by id, so the rejected draft is replaced in place: the permanent
    conversation history keeps only the answer the user actually got.
"""

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.graph.history import split_current_turn
from app.graph.nodes.web_search import is_web_source
from app.graph.state import AgentState

SYSTEM_PROMPT = (
    "You are VoiceGraph, a concise research assistant. Answer the question "
    "using ONLY the provided context chunks. Cite the chunk number(s) you "
    "used in square brackets, e.g. [1] or [2][3]. If the context does not "
    "contain the answer, say you don't have enough information — do not "
    "improvise. Answer in plain, speakable sentences — your answers will be "
    "read aloud. Never use lists, tables or Markdown; say the items in a "
    "flowing sentence instead."
)

# Next to the question, not in the system prompt — the same lesson as the web
# provenance rule below. Live (Stage 6): asked for "my actual salary versus
# the CTC" against a letter that never says "CTC", gpt-4o added the learning
# incentive to the gross and announced a "maximum CTC" in 3/3 first drafts,
# with this rule in the SYSTEM prompt. The critic caught it every time, at the
# cost of a regeneration. Wording matters both ways: an unconditional "say
# they don't use that term" made plain answers end with "This is the term used
# in the provided context."; an "only if never mentioned" version made it
# refuse paraphrases. This one: clean on 5 everyday questions (2 runs each)
# and 3/3 first drafts honest on the CTC question. "The DOCUMENTS don't use that
# term" since gpt-6-luna: from "say they don't", it answered "They don't use the
# term CTC" (4/4) — who is "they", when you hear it?
OWN_TERMS_INSTRUCTION = (
    "If the question uses a term the chunks don't use (for example a different "
    "name for an amount), never work out a figure for it and never guess how it "
    "relates to what they say: say the documents don't use that term, then give the "
    "closest thing they do state, in their own words (for example a total they "
    "name). When the question only puts something the chunks do describe in "
    "everyday words, answer normally, with no remarks about wording."
)

# Added to the PROMPT only when the chunks come from the web. A general
# system-prompt rule ("if a source starts with 'web:', say so") was ignored
# live — gpt-4o answered "The capital of Australia is Canberra [1][2]." — and
# for a voice product, provenance you can't hear doesn't exist.
WEB_PROVENANCE_INSTRUCTION = (
    "These chunks come from a live web search the user approved, NOT from "
    "their own documents. Begin your answer by saying so out loud, e.g. "
    "'According to a web search, ...'."
)

# The user asked for the web, and their documents had something too.
MIXED_SOURCES_INSTRUCTION = (
    "Chunks whose source starts with 'web:' come from a web search the user "
    "asked for; the others are from the user's own documents. Prefer the "
    "documents. Use the web chunks only for what the documents don't cover, and "
    "when you do, say so out loud, e.g. 'According to a web search, ...'."
)

CORRECTION_INSTRUCTION = (
    "A reviewer checked your previous answer against the context chunks and "
    "found problems. Write a corrected answer: fix or remove every claim the "
    "reviewer flagged, keep only claims the chunks support, and make each "
    "citation point to the chunk that actually says it. If the chunks don't "
    "support an answer, say you don't have enough information."
)


def format_context(documents: list[Document]) -> str:
    """Numbered chunks — shared with `reflect`, so the critic checks the
    same [n] numbering the answer cited."""
    return "\n\n".join(
        f"[{i}] (source: {doc.metadata.get('source', 'unknown')})\n{doc.page_content}"
        for i, doc in enumerate(documents, start=1)
    )


def make_generate_node(model: BaseChatModel):
    def generate(state: AgentState) -> dict:
        _, this_turn = split_current_turn(state["messages"])
        prompt = (
            f"Context chunks:\n{format_context(state['documents'])}\n\n"
            f"Question: {state['question']}\n\n{OWN_TERMS_INSTRUCTION}"
        )
        parts = state.get("sub_questions") or []
        if parts:
            # Eval set: with both facts in one chunk, "PF contribution? And
            # gratuity eligibility?" sometimes got only the first part answered.
            # No numbers: listed as "(1) … (2) …", the answer came back numbered
            # the same way — odd on screen, and read aloud as "one… two…".
            prompt += (
                "\n\nThis question has several parts; answer each of them, in flowing "
                "sentences with no numbering: " + " / ".join(parts)
            )
        web = [is_web_source(doc) for doc in state["documents"]]
        if web and all(web):
            prompt += f"\n\n{WEB_PROVENANCE_INSTRUCTION}"
        elif any(web):
            prompt += f"\n\n{MIXED_SOURCES_INSTRUCTION}"
        critique = state.get("answer_critique", "")
        rejected = this_turn[-1] if critique else None
        if rejected is not None:
            prompt += (
                f"\n\nYour previous answer:\n{rejected.content}\n\n"
                f"Reviewer's critique:\n{critique}\n\n{CORRECTION_INSTRUCTION}"
            )
        response = model.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)])
        if rejected is None:
            return {"messages": [response]}
        return {
            "messages": [response.model_copy(update={"id": rejected.id})],
            "generation_retries": state["generation_retries"] + 1,
        }

    return generate
