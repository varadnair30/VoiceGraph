"""Keyterms — the words in YOUR documents that speech recognition gets wrong.

Flux STT supports keyterm prompting (repeated `keyterm=` parameters, up to
100): it biases recognition toward the listed terms. Probe (TTS-spoken
sentences -> Flux, with and without keyterms): "Qdrant" was heard as
"student", "LangGraph" as "Landgraf", a person's name as a different one,
"Shopkart" as "Shop Cart", "Xcelerate" as "accelerate" — all fixed with the
terms listed. Live, a user's "NTC" came out as "MTC". (Names are stand-ins.)

Where they come from, at voice start-up:
  - the documents: acronyms (NTC, CTC, PF), mixed-case names (LangGraph),
    and capitalised words that never appear in lower case anywhere in the
    text (Xcelerate, Chennai, people's names) — ordinary words like "Company"
    or "Training" also show up in lower case somewhere and are skipped.
    Seen at least twice, most frequent first.
  - VOICE_KEYTERMS: comma-separated terms of your own, always included.
Note: the terms are sent to Deepgram with the audio stream.
"""

import re
from collections import Counter

MAX_KEYTERMS = 50  # Flux allows 100; fewer keeps the bias focused
_WORD = re.compile(r"\b[A-Za-z][A-Za-z0-9&'\-]*[A-Za-z0-9]\b")
_ACRONYM = re.compile(r"^[A-Z][A-Z0-9&]{1,5}$")
_MIXED_CASE = re.compile(r"^[A-Za-z][a-z0-9]+[A-Z][A-Za-z0-9]*$")
_CAPITALISED = re.compile(r"^[A-Z][a-z]{2,}$")
# Words that are formatting or grammar, never names (compared upper-cased, so
# a sentence-start "The" in a short document can't get in either).
_NOT_TERMS = {"YOU", "OUR", "PLEASE", "KINDLY", "HERE", "THERE", "THESE", "THOSE", "SUCH", "EACH", "UPON", "SHALL",
              "MAY", "MUST", "SHOULD", "WOULD", "COULD", "HAVE", "HAS", "ARE", "WAS", "WERE", "WHICH", "WHAT", "WHEN",
              "WHERE", "WHO", "HOW", "WHY", "ALSO", "THEN", "THAN", "THEIR", "THEY", "SHE", "HIS", "HER", "ITS",
              "PDF", "THE", "AND", "FOR", "OF", "TO", "IN", "ON", "AM", "PM", "NA", "NO", "OK", "ID", "AT", "BY", "IS",
              "IT", "OR", "AN", "AS", "BE", "IF", "WE", "US", "MR", "MS", "DR", "SR", "JR", "ETC", "PER", "ALL", "ANY",
              "NOT", "YES", "DEAR", "NOTE", "DATE", "PAGE", "NAME", "WITH", "FROM", "THIS", "THAT", "YOUR", "WILL"}


def extract_keyterms(texts: list[str], limit: int = MAX_KEYTERMS) -> list[str]:
    counts: Counter = Counter()
    lower = set()
    for text in texts:
        for word in _WORD.findall(text):
            if word.islower():
                lower.add(word)
            else:
                counts[word] += 1
    terms = [
        word for word, n in counts.most_common()
        if n >= 2 and word.upper() not in _NOT_TERMS and (
            _ACRONYM.match(word) or _MIXED_CASE.match(word)
            or (_CAPITALISED.match(word) and word.lower() not in lower)
        )
    ]
    return terms[:limit]


def merge_keyterms(own: str, from_documents: list[str], limit: int = MAX_KEYTERMS) -> list[str]:
    """VOICE_KEYTERMS first (always kept), then the documents' terms."""
    merged: list[str] = []
    for term in [t.strip() for t in own.split(",")] + from_documents:
        if term and term.lower() not in {m.lower() for m in merged}:
            merged.append(term)
    keep = max(limit, len([t for t in own.split(",") if t.strip()]))
    return merged[:keep]
