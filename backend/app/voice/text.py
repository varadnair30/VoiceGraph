"""Text <-> speech helpers: what to say, in what pieces, and how to hear yes/no.

speakable(): answers are written for a screen — "[1][2]" citations, "web:"
source URLs, Markdown. Read aloud, those become "bracket one bracket two".
They're stripped for SPEECH only; the printed transcript keeps them.
"According to a web search..." stays: provenance must be audible.

SentenceBuffer: TTS starts sooner on a short first sentence than on a whole
paragraph, so answers are sent to TTS a sentence at a time — and in
`streaming` mode, sentences are cut out of the token stream as they finish.

parse_yes_no(): the web-search gate by voice. Only clear agreement approves;
clear refusal declines; anything else (mumbles, "maybe", a question) is
None — the session asks once more, then treats it as NO. Like the typed
gate, it fails closed. gate_reply_question() runs first: a reply that
carries a question of its own is that question, not a yes or a no.

is_goodbye(): "Okay, bye" ends the voice session instead of being searched.

clean_spoken(): filler sounds and lead-ins out of a spoken question before
it is searched.
"""

import re

# [1]  [1][2]  [1], [2], and [3] (live: spoken as "chunks,, and.")
_CITATION = re.compile(r"\s*\[\d+\](?:(?:\s*,\s*|\s*,?\s*and\s+|\s*)\[\d+\])*")
_MULTI_CITATION = re.compile(r"\s*\[(?:\d+\s*,\s*)+\d+\]")  # [1, 2]
_URL = re.compile(r"(?:web:\s*)?https?://\S+")
_MARKDOWN = re.compile(r"[*_`#>]+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


_LIST_MARKER = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")
# "(1) Mumbai. (2) Not specified." inside a sentence — but not "section 3(1)".
_INLINE_NUMBER = re.compile(r"(?:(?<=\s)|^)\(\d{1,2}\)\s+")


def _lines_as_sentences(text: str) -> str:
    """A Markdown list read aloud runs together ("...per month 2. Food Card...").
    Each line becomes its own sentence, list markers dropped (seen live: an
    answer listing salary components as "1. ... 2. ... 3. ...")."""
    sentences = []
    for line in text.splitlines():
        line = _LIST_MARKER.sub("", line).strip()
        if not line:
            continue
        if line[-1] not in ".!?:":
            line += "."
        sentences.append(line)
    return " ".join(sentences)


_FILENAME = re.compile(r"\b([\w\-]+)\.(?:pdf|docx?|pptx|csv|md|txt)\b", re.IGNORECASE)


def _spoken_filename(match: re.Match) -> str:
    """"acme_policy.pdf" -> "acme policy": an answer can still name a
    document (from the user's question or the context), and "acme
    underscore policy dot pdf" is not something anyone wants to hear."""
    return re.sub(r"[_\-]+", " ", match.group(1))


def speakable(text: str) -> str:
    text = _FILENAME.sub(_spoken_filename, text)
    text = _lines_as_sentences(text.replace("₹", " rupees "))
    text = _INLINE_NUMBER.sub("", text)
    text = _CITATION.sub("", text)
    text = _MULTI_CITATION.sub("", text)
    text = _URL.sub("", text)
    text = _MARKDOWN.sub("", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)  # "Canberra ." -> "Canberra."
    text = re.sub(r"([.!?])\.+", r"\1", text)  # "Canberra.." (a line already ended in ".")
    return re.sub(r"\s{2,}", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_END.split(text.strip()) if part.strip()]


class SentenceBuffer:
    """Feed streamed text; get back each sentence once it's complete."""

    def __init__(self):
        self._pending = ""

    def feed(self, text: str) -> list[str]:
        self._pending += text
        parts = _SENTENCE_END.split(self._pending)
        if len(parts) == 1:
            return []
        self._pending = parts[-1]
        return [part.strip() for part in parts[:-1] if part.strip()]

    def flush(self) -> list[str]:
        rest, self._pending = self._pending.strip(), ""
        return [rest] if rest else []

    def reset(self) -> None:
        self._pending = ""


# A reply STARTING with one of these is agreement ("yes", "sure, go on",
# "haan" — Hindi yes, for Indian-English speakers). NOT "okay": live, "Okay.
# Got it. Thanks." (an acknowledgement) approved a web search. A bare "okay"
# is now unclear, so the user is asked to say yes or no; "okay, go ahead"
# still approves through the phrase.
_YES_FIRST = {"yes", "yeah", "yep", "yup", "sure", "please", "go", "haan", "han", "ji",
              "absolutely", "definitely", "correct", "right"}
_YES_PHRASES = ("go ahead", "do it", "search the web", "please do")
# Any of these ANYWHERE is refusal ("no", "not now", "nahi" — Hindi no).
_NO_WORDS = {"no", "nope", "nah", "don't", "dont", "not", "never", "stop", "cancel", "nahi", "na", "skip"}


def _plain_words(transcript: str) -> list[str]:
    return re.sub(r"[^a-z' ]", " ", transcript.lower()).split()


def parse_yes_no(transcript: str) -> bool | None:
    """True (approve), False (decline), None (unclear: ask again).
    Only-yes approves, only-no declines; mixed ("no problem, go ahead") or
    unrecognised replies are None — the gate fails closed after one re-ask."""
    words = _plain_words(transcript)
    if not words:
        return None
    joined = " ".join(words)
    says_yes = words[0] in _YES_FIRST or any(phrase in joined for phrase in _YES_PHRASES)
    says_no = bool(set(words) & _NO_WORDS)
    if says_yes == says_no:
        return None
    return says_yes


# What a plain answer to "Should I search the web?" is made of. A reply with
# three or more OTHER words is carrying a question of its own.
_CONSENT_WORDS = _YES_FIRST | _NO_WORDS | {
    "uh", "um", "hmm", "oh", "well", "so", "okay", "ok", "got", "ahead", "do", "it", "it's", "its", "that", "this",
    "search", "the", "web", "for", "me", "you", "can", "and", "then", "just", "now", "later", "maybe",
    "thanks", "thank", "fine", "i", "i'm", "think", "a", "to", "of", "with", "let's", "lets",
}
_LEADING_DECISION = re.compile(
    r"^(?:\W*\b(?:uh+|um+|hmm+|oh|no|nope|nah|yes|yeah|yep|okay|ok|sure|so|well)\b[\s,.!]*)+", re.IGNORECASE
)


def gate_reply_question(transcript: str) -> str | None:
    """The new question inside a reply to the web-search proposal, or None
    for a plain yes/no. Seen live: "Uh, no. No. You can answer me this. Can I
    freelance while working at the company?" was read as "no" and the
    question was lost; "...what happens if I do NOT accept the letter?" was
    read as a decline because of its "not"."""
    content = [word for word in _plain_words(transcript) if word not in _CONSENT_WORDS]
    if len(content) < 3:
        return None
    return _LEADING_DECISION.sub("", transcript).strip() or transcript


# Closing remarks: every word comes from here, and one of _GOODBYE is in it.
_CLOSING_WORDS = {
    "okay", "ok", "yeah", "yep", "yes", "no", "alright", "all", "right", "so", "then", "well", "thanks",
    "thank", "you", "very", "much", "great", "cool", "perfect", "got", "it", "that", "that's", "thats",
    "that'll", "is", "will", "be", "for", "now", "today", "bye", "goodbye", "good", "night", "quit", "exit",
    "stop", "listening", "see", "later", "i'm", "im", "i", "am", "done", "we're", "we", "are", "nothing",
    "else", "the", "session", "end", "uh", "um",
}
_GOODBYE = re.compile(
    r"\b(?:bye|goodbye|good night|quit|exit|stop listening|see you|that'?s all|that is all"
    r"|that'?ll be all|that will be all|that'?s it|i'?m done|i am done|we'?re done|nothing else"
    r"|end the session)\b"
)


def is_goodbye(transcript: str) -> bool:
    """"Okay. Bye.", "That will be all. Thank you.", "Quit." — seen live as a
    clarifying question, a 3-search lookup of "Okay. Bye." and a web-search
    offer. Only a reply made ENTIRELY of closing words counts, so "tell me
    the exit clause" is still a question."""
    words = _plain_words(transcript)
    if not words or "?" in transcript or any(word not in _CLOSING_WORDS for word in words):
        return False
    return bool(_GOODBYE.search(" ".join(words)))


_DISFLUENCY = re.compile(r",?\s*\b(?:uh+|um+|uhm|erm|hmm+|mm+)\b[,.]?", re.IGNORECASE)
_FILLER_LIKE = re.compile(r",\s*like,", re.IGNORECASE)
_LEAD_IN = re.compile(r"^(?:\s*\b(?:okay|ok|so|well|alright|yeah|and|i'm like)\b[\s,.!]*)+", re.IGNORECASE)
_I_WANT_TO_KNOW = re.compile(r"^\s*i (?:want|wanted|would like|'d like) to know,?\s*(?:that\s+)?", re.IGNORECASE)


def clean_spoken(text: str) -> str:
    """A spoken question as a SEARCH would want it. Seen live: "Okay. So, uh,
    I want to know, like, let's say that if I, uh, accept the offer..." was
    embedded and searched word for word. Filler sounds, a parenthetical
    ", like," and lead-ins ("okay so", "I want to know that") go; the words
    that carry meaning stay. The transcript printed as "You:" is untouched."""
    cleaned = _DISFLUENCY.sub(" ", text)
    cleaned = _FILLER_LIKE.sub(",", cleaned)
    cleaned = _LEAD_IN.sub("", cleaned)
    cleaned = _I_WANT_TO_KNOW.sub("", cleaned)
    cleaned = re.sub(r"\s+([,.!?])", r"\1", re.sub(r"\s{2,}", " ", cleaned)).strip(" ,")
    if not cleaned:
        return text.strip()
    return cleaned[0].upper() + cleaned[1:]
