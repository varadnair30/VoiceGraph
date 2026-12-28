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
   product. The same model call therefore first decides whether there is
   anything to SEARCH FOR; if not, `clarification` holds a question to ask
   back and the router sends the turn to `clarify` (no retrieval at all).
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

Stage 6 (first real voice session) found two over-triggers, both fixed by
giving the check the user's DOCUMENT NAMES (names only — descriptions made it
invent subjects) and two explicit rules (probe: 10 cases x 2 runs):
  - "what company issued THIS OFFER LETTER?" asked "which offer letter?" with
    exactly one document loaded -> references to the documents are clear.
  - "which components make up the FBA?" asked "what is FBA?" — an unfamiliar
    acronym is not a missing referent; the document defines it -> search.
  Result 18/20, bare "it"/"that"/"they" still asked back. The remaining miss
  ("what is a node THAT routes...?" -> "what do you mean by node?") is
  avoided upstream: the word filter now flags "that" only where it can be a
  reference — near the start ("is that...", "explain that") or at the end
  ("what about that?") — not as grammar ("a node that routes").
  Live voice re-check, then two more issues with names in the prompt: the
  rewrite started INSERTING file names ("...in the acme_policy.pdf
  document?") — and the next follow-up inherited that file, so a warranty
  question was searched in the wrong document — and "who works in Chennai?"
  mid-conversation was asked back. Prompt rules fixed the inheritance; two
  CODE guards make the rest deterministic instead of hoping gpt-4o-mini
  complies: file names are stripped from rewrites (plain_filenames), and an
  "unclear" verdict is overruled when the question contains no vague
  reference at all (it/this/they/"the second one"...).

Stage 6, third live session — more jobs for the same call:
  4. SMALL TALK. "Okay. Got it." was asked "what would you like to know more
     about?", "That will be all. Thank you." got "what do you mean by 'that
     will be all'?". Thanks, acknowledgements and greetings now get a short
     reply (in `clarification`, so the turn takes the clarify path: no
     search). GUARD: only a short message that asks nothing can be small
     talk — a model verdict on anything longer, or with a question word or
     "?", is ignored, so a real question is never swallowed.
  5. EXPLICIT WEB REQUESTS. "Can you search the web if I don't accept the
     offer?" is approval in the user's own words (WEB_REQUEST, read from
     the question, not the model): `web_search_approved` starts True, the
     rewrite drops the request, the documents are searched first, and the
     gate passes straight to the web if they don't answer it.
     Live, the rewrite turned "nothing here about overtime pay, right? Can you
     check over the web what Indian law says?" into "is there anything about
     overtime pay in the documents?" — the web was searched for THAT. The
     rewrite is now what to look up on the web, keeping a documents question
     asked in the same breath (probe: 5/7 -> 7/7, twice).
  6. COMPOUND QUESTIONS. "What happens if I fail the assessment, and what if
     I don't accept the offer?" searched as one sentence found 1 relevant
     chunk in 3 searches. The model now also lists the separate PARTS
     (at most 3); retrieve searches each on the first pass. First messages
     are only sent to the model when they look compound (might_be_compound:
     two "?", "and what/how/if...", or 25+ words) — a long voice question
     costs one call, a short one still none.

December 2026, the switch to gpt-6-luna:
  - Asked whether the question IS CLEAR (a yes/no field, as gpt-4o-mini was),
    Luna judged the pronoun instead: "do they pay for books?" as a first
    message got "who do you mean by 'they'?". It searched 17 of 60 such
    questions, gpt-4o-mini 57 — and the eval set, which has none, still passed
    32/32. Asked for the NEXT STEP (search / ask_back), with examples of both:
    98 of 100, and all 100 vague ones still asked back (20 + 20 questions, set
    aside while the prompt was chosen, asked repeatedly). Small wording changes
    move this a lot, so re-measure after editing step 1.
  - Told only to ask "what they mean", it said "What are you asking whether is
    any good?". Step 2 now asks what the unclear WORD refers to.
"""

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.graph.history import format_transcript, recent_history
from app.graph.state import AgentState

# References that are meaningless without context. A cheap pre-filter only:
# a match means "ask the model", not "unclear".
VAGUE_REFERENCE = re.compile(
    r"\b(it|its|this|these|those|they|them|the thing"
    r"|the (?:other|first|second|third|last|next|previous|same) one)\b",
    re.IGNORECASE,
)
# "that" only where it can be a REFERENCE: within the first three words ("is
# that true?", "explain that") or at the end ("what about that?") — not as
# grammar joining a description to a noun ("a node that routes").
BARE_THAT = re.compile(r"^\W*(?:\w+\W+){0,2}that\b|\bthat\W*$", re.IGNORECASE)
# ...but not when the question says right away what "that" is: "that thing
# WHERE the graph decides…", "that rule ABOUT notice". Eval set: "what is that
# thing where the graph decides where to go next?" was sometimes asked back.
DESCRIBED_THAT = re.compile(
    r"\bthat\s+(?=\w+(?:\s+\w+)?\s+(?:where|which|who|whom|whose|when|about|for|of|on|in|from|with)\b)",
    re.IGNORECASE,
)
# The user asking for the web in so many words — the approval is THEIRS.
# Narrow on purpose: "check if online payments are allowed" and "look at the
# web policy section" are not requests — "the web/internet" must end the
# phrase or lead into what to look for. Live, "is it possible for you to
# check it OVER the web?" was missed by the first, narrower version.
_WEB_TAIL = (
    r"(?=\s*(?:$|[,.?!;:]|\b(?:for|about|if|whether|to|and|or|what|how|why|when|who|which|where"
    r"|too|as|please|instead|then|now)\b))"
)
WEB_REQUEST = re.compile(
    r"\b(?:search|check|look|find|browse)\b[^.?!]{0,30}?\b(?:on|in|over|from|via|using|across|through)?\s*"
    r"(?:the\s+(?:web|internet)|google)\b" + _WEB_TAIL
    + r"|\b(?:search|check|look(?:\s+(?:it|that|this))?\s+up|find(?:\s+(?:it|that|this))?)\s+online\b"
    r"|\bgoogle\s+(?:it|that|this|for)\b"
    r"|\b(?:do|run|try)\s+a\s+web\s+search\b",
    re.IGNORECASE,
)
SMALL_TALK_WORDS = re.compile(
    r"\b(?:thanks|thank|okay|ok|got it|great|cool|perfect|awesome|nice|alright|hi|hello|hey|cheers)\b",
    re.IGNORECASE,
)
_COMPOUND = re.compile(
    r"\b(?:and|also|plus)\b[^.?!]{0,40}?\b(?:what|how|why|when|where|who|which|whether|if|can|could|do|does|is|are)\b",
    re.IGNORECASE,
)
MAX_PARTS = 3
_ASKS_SOMETHING = re.compile(
    r"\b(?:what|how|why|when|where|who|whom|which|whose|explain|tell|summari[sz]e|describe|list"
    r"|define|compare|show|find|search|check)\b",
    re.IGNORECASE,
)

CONTEXTUALIZE_PROMPT = (
    "You prepare a user's question for a search over the user's own documents.\n"
    "0. First: is the message only small talk — thanks, an acknowledgement ('okay, "
    "got it'), a greeting — asking for nothing? If so, set is_small_talk and write "
    "a short, friendly one-sentence reply suitable to be read aloud; skip the steps "
    "below. A message that asks anything at all is NOT small talk.\n"
    "1. Decide whether there is anything to look up (then `next_step` is 'search'). "
    "Leave out words like 'it', 'they', 'this' and 'that' and see what remains. If the "
    "rest names a thing, an event or a rule, search, even when you can't tell who or "
    "what 'it' is: the documents will show that. Ask back ONLY when just general words "
    "remain and neither the conversation nor the document names say what is meant — e.g. "
    "'how does it work?' as the first message, or 'which one is better?' when nothing was "
    "compared. Never guess such a subject.\n"
    "   Also search for:\n"
    "   - questions unrelated to the documents or to the conversation so far (the "
    "search will decide; that is not your job);\n"
    "   - unfamiliar names, terms or acronyms — e.g. 'what is the CTC split?', "
    "'explain the PF rules': search for them as written, never ask what they mean;\n"
    "   - references to the user's documents ('this document', 'the letter', 'the "
    "file I uploaded') when a listed document name fits.\n"
    "   Examples, each as a FIRST message. Search: 'why does it keep retrying the "
    "search?', 'do they reimburse taxis?', 'can it work offline?', 'how does it choose "
    "a supplier?', 'what do they do about late payments?'. Ask back: 'how does it "
    "work?', 'is it any good?', 'can I change it?', 'what are they for?', 'explain "
    "that'.\n"
    "2. If you ask back, write one short, friendly question asking what the unclear "
    "word refers to, the way a person would say it aloud (e.g. for 'are they any good?': "
    "'Who or what do you mean by \"they\"?').\n"
    "3. If you search, rewrite the question so it stands alone: replace references like "
    "'it', 'that' or 'the second one' with what they refer to in the conversation. "
    "The document names are ONLY for deciding the next step: never put a file name in the "
    "rewrite, and never narrow a question to a document the user didn't name in THIS "
    "question — a new topic doesn't inherit the previous turn's document. If the "
    "user asks you to search the web or look something up online, rewrite it as the "
    "question they want answered FROM THE WEB — what to look up, with its subject taken "
    "from the conversation — leaving out the request itself and any check about their "
    "documents (e.g. 'there's nothing here about overtime pay, right? can you check "
    "online what Indian law says?' -> 'What does Indian law say about overtime pay?'). "
    "If the same message ALSO asks a separate question about their documents, keep "
    "both questions (e.g. 'how many leave days do I get? also check online if that is "
    "normal' -> 'How many leave days do I get, and is that normal?'). "
    "If it already stands alone, keep it unchanged. "
    "Do not answer it.\n"
    "4. If you search and the message asks two or more SEPARATE things (e.g. 'what "
    "happens if I fail the test, and what if I decline the offer?'), also list each one "
    "as its own standalone question in `parts` (at most 3). One question — even a long "
    "one — has no parts."
)

FALLBACK_CLARIFICATION = "Could you tell me a bit more about what you're asking?"
FALLBACK_SMALL_TALK = "You're welcome."


# Field ORDER matters: the model commits to next_step before it writes a rewrite,
# so it can't talk itself into a subject first. (Not a docstring: that would be
# sent to the model as part of the reply format.)
class Contextualized(BaseModel):
    is_small_talk: bool = Field(
        default=False,
        description="True only if the message is thanks, an acknowledgement or a greeting that asks nothing",
    )
    reply: str = Field(default="", description="If small talk: a short, friendly one-sentence reply")
    next_step: Literal["search", "ask_back"] = Field(
        description="'search' if the message names anything that could be looked up, whoever or "
        "whatever 'it' or 'they' is; 'ask_back' only if nothing but general words remains"
    )
    clarifying_question: str = Field(
        default="", description="If you ask back: one short question asking what the user means"
    )
    question: str = Field(
        default="",
        description="If you search: the question rewritten to stand alone (unchanged if it already does)",
    )
    parts: list[str] = Field(
        default_factory=list,
        description="If it asks several separate things: each as a standalone question; else empty",
    )


# (question, recent history) -> Contextualized
Contextualizer = Callable[[str, list[BaseMessage]], Contextualized]


_FILENAME = re.compile(r"\b([\w\-]+)\.(?:pdf|docx?|pptx|csv|md|txt)\b", re.IGNORECASE)


def plain_filenames(text: str) -> str:
    """GUARD: "acme_policy.pdf" -> "acme policy" in a rewrite. Search doesn't
    use file names, and a name the rewrite inserted stuck to every later
    follow-up and was read aloud ("acme underscore policy dot pdf")."""
    return _FILENAME.sub(lambda m: re.sub(r"[_\-]+", " ", m.group(1)), text)


def might_be_vague(question: str) -> bool:
    return bool(VAGUE_REFERENCE.search(question) or BARE_THAT.search(DESCRIBED_THAT.sub("", question)))


def asks_for_web(question: str) -> bool:
    return bool(WEB_REQUEST.search(question))


def could_be_small_talk(question: str) -> bool:
    """GUARD: short, no "?", no question word. Anything else is searched,
    whatever the model says."""
    return len(question.split()) <= 12 and "?" not in question and not _ASKS_SOMETHING.search(question)


def might_be_compound(question: str) -> bool:
    return question.count("?") >= 2 or len(question.split()) >= 25 or bool(_COMPOUND.search(question))


def might_be_small_talk(question: str) -> bool:
    return could_be_small_talk(question) and bool(SMALL_TALK_WORDS.search(question))


def contextualize_messages(
    question: str, history: list[BaseMessage], documents: list[str]
) -> list[BaseMessage]:
    conversation = (
        f"Conversation:\n{format_transcript(history)}"
        if history
        else "Conversation: (none — this is the first message)"
    )
    names = ", ".join(documents) if documents else "(none)"
    return [
        SystemMessage(content=CONTEXTUALIZE_PROMPT),
        HumanMessage(
            content=f"{conversation}\n\nThe user's documents: {names}\n\nQuestion: {question}"
        ),
    ]


def make_llm_contextualizer(
    model: BaseChatModel, document_names: Callable[[], list[str]] = lambda: []
) -> Contextualizer:
    """`document_names` is read on every call, so new uploads count at once."""
    structured = model.with_structured_output(Contextualized)

    def contextualize(question: str, history: list[BaseMessage]) -> Contextualized:
        return structured.invoke(contextualize_messages(question, history, document_names()))

    return contextualize


# Stage 8 (latency): search + grade the user's words WHILE the rewrite runs.
# The rewrite is an LLM call (~1-3.5 s); when it comes back unchanged — 4/10
# realistic follow-ups, and first messages that keep their words — retrieve and
# grade_documents reuse the results instead of repeating ~1-1.5 s of work.
# When it changed, the early results are dropped: answers are identical either
# way. Not tried where they could never be reused (compound questions get
# parts, web requests get rewritten).
_SPECULATION = ThreadPoolExecutor(max_workers=4, thread_name_prefix="speculative-search")
_LEAD = re.compile(r"^(?:\s*(?:okay|ok|so|and|uh|um|well)\b[\s,.!]*)+", re.IGNORECASE)


def same_question(a: str, b: str) -> bool:
    """Equal but for case, punctuation and a leading "okay/so/and"."""
    norm = lambda text: " ".join(re.sub(r"[^a-z0-9 ]", " ", _LEAD.sub("", text).lower()).split())  # noqa: E731
    return norm(a) == norm(b)


def make_contextualize_question_node(
    contextualizer: Contextualizer, history_turns: int, speculate: Callable[[str], list[dict]] | None = None
):
    def contextualize_question(state: AgentState) -> dict:
        *earlier, latest = state["messages"]
        question = asked = latest.content
        history = recent_history(earlier, history_turns)
        clarification = ""
        small_talk = False
        parts: list[str] = []
        early = None
        web_requested = asks_for_web(question)
        compound = might_be_compound(question)
        if history or might_be_vague(question) or might_be_small_talk(question) or web_requested or compound:
            # Only plain follow-ups: a vague question is usually asked back or
            # rewritten, a compound one gets parts, a web request a new wording.
            if speculate is not None and history and not (web_requested or compound or might_be_vague(question)
                                                           or might_be_small_talk(question)):
                early = _SPECULATION.submit(speculate, question)
            result = contextualizer(question, history)
            if result.is_small_talk and could_be_small_talk(question):
                small_talk = True
                clarification = result.reply.strip() or FALLBACK_SMALL_TALK
            elif result.next_step == "search":
                if history or web_requested:
                    question = plain_filenames(result.question.strip() or question)
                # else GUARD: a first message has nothing to resolve, so it keeps
                # the user's words. Eval set: the rewrite of "how many sick leave
                # days, and how long is probation?" was sometimes just its first
                # half — with no parts listed, the second half was lost.
                parts = [plain_filenames(p.strip()) for p in result.parts if p.strip()][:MAX_PARTS]
                if len(parts) < 2:
                    parts = []  # one part is just the question
            elif not might_be_vague(question):
                # GUARD: asking back needs evidence IN the question — a vague
                # reference. Without one, the model's choice is overruled and
                # the question goes to search as asked (live: "who works in
                # Chennai?" and "what is FBA?" were asked back).
                pass
            else:
                clarification = result.clarifying_question.strip() or FALLBACK_CLARIFICATION
        prefetched = None
        if early is not None and not (clarification or small_talk or parts) and same_question(asked, question):
            try:
                prefetched = {"question": question, "graded": early.result()}
            except Exception:  # noqa: BLE001 — the early search failed: just search normally
                prefetched = None
        return {
            "prefetched": prefetched,
            "question": question,
            "search_query": question,
            "retrieval_retries": 0,
            "clarification": clarification,
            "answer_critique": "",
            "generation_retries": 0,
            "web_search_approved": web_requested and not small_talk,
            "small_talk": small_talk,
            "sub_questions": parts,
        }

    return contextualize_question
