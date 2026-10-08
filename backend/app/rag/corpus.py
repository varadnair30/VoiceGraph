"""Corpus descriptions — what the documents are about, kept current automatically.

`transform_query` rewrites vague questions INTO the documents' vocabulary,
so it needs to know what they're about. A fixed CORPUS_DESCRIPTION goes stale
the moment data/ changes; this builds it from the documents themselves.

PER DOCUMENT, at ingestion (once per file VERSION, again when the user's
description changes — never per question, which would cost ~1s of every
voice answer):
  a cheap model (settings.grader_model) reads a sample of the document and
  the user's optional "what this is about", and returns a one-line
  description. Rules:
    - the user's text sets purpose and audience, and its concrete details
      the sample can't show (who it's for, country, company) are KEPT;
    - the document supplies the topics;
    - if the user's text clearly describes something else, the description
      comes from the content and the mismatch is FLAGGED back to the user
      (a wrong description would silently steer every rewrite).
Stored in settings.corpus_file (default .voicegraph/corpus.json), keyed by
file name; deleted files drop out.

ASSEMBLED, also at ingestion: "file: description; file: description".
Over `max_chars` it's condensed into one description (cached until the set
of descriptions changes). The rewriter reads it at RUNTIME through
`CorpusStore.current` — a cheap, mtime-cached file read — so a new upload
changes the very next rewrite, with no restart and no LLM call in the
question path.

CORPUS_DESCRIPTION in .env is now a manual OVERRIDE: set it and it's used
verbatim; leave it empty and the automatic one is used.

Used ONLY by transform_query, never by the clarity check: live probes showed
a corpus description makes the clarity check invent subjects ("what is it
used for?" -> "What is LangGraph used for?").

Live probe of the description prompt (gpt-4o-mini, 5 cases x 2 runs: fits /
no description / conflicting / vague / adds purpose): verdicts 10/10. The
first wording dropped "in India" from "Rules for employees in India" while
accepting it; requiring the user's concrete details to be kept fixed it.
"""

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config import settings
from app.rag.parsers import ParsedFile

GENERIC_DESCRIPTION = "the user's own documents"
SAMPLE_CHARS = 3000
STORE_VERSION = 1

DESCRIBE_PROMPT = (
    "You write a one-line description of a document for a search system; it is used to "
    "rewrite vague questions into the document's own vocabulary.\n"
    "1. content_topics: from the document sample ONLY, what it covers — concrete topics and key terms.\n"
    "2. If the user described the document, decide whether that description FITS the content. "
    "It fits unless it clearly describes a different document or subject; a vague or partial "
    "description still fits. If it doesn't fit, `note` says in one short sentence what the "
    "document actually seems to be. With no user description, user_description_fits is null.\n"
    "3. description (at most 25 words): if the user's description fits, it MUST keep every "
    "concrete detail the user gave that the sample doesn't show (who it's for, country, company, "
    "purpose) — the user knows things the sample can't — then add the content's topics. If it "
    "doesn't fit or there is none, describe from the content only. Use the document's own terms."
)

CONDENSE_PROMPT = (
    "Combine these per-document descriptions into ONE description of the whole collection, "
    "at most {max_chars} characters. Keep the concrete domain terms (they steer search); drop "
    "file names and filler. Return only the description."
)


class DocumentDescription(BaseModel):
    """Field ORDER matters: the model reads the content before judging the
    user's text, and judges before it writes the final line."""

    content_topics: str = Field(description="What the document covers, from its content ONLY")
    user_description_fits: bool | None = Field(
        description="null if the user gave no description; else whether it fits the content"
    )
    note: str = Field(description="If the user's description does NOT fit: what the document actually is")
    description: str = Field(description="The final one-line description for search, at most 25 words")


# (file name, document sample, user's description or None) -> DocumentDescription
Describer = Callable[[str, str, str | None], DocumentDescription]
# (per-document lines, max characters) -> one description
Condenser = Callable[[list[str], int], str]


def make_llm_describer(model: BaseChatModel) -> Describer:
    structured = model.with_structured_output(DocumentDescription)

    def describe(name: str, sample: str, user_description: str | None) -> DocumentDescription:
        return structured.invoke(
            [
                SystemMessage(content=DESCRIBE_PROMPT),
                HumanMessage(
                    content=f"File: {name}\nUser's description: {user_description or '(none)'}\n\n"
                    f"Document sample:\n{sample}"
                ),
            ]
        )

    return describe


def make_llm_condenser(model: BaseChatModel) -> Condenser:
    def condense(lines: list[str], max_chars: int) -> str:
        response = model.invoke(
            [
                SystemMessage(content=CONDENSE_PROMPT.format(max_chars=max_chars)),
                HumanMessage(content="\n".join(lines)),
            ]
        )
        return response.content.strip()[:max_chars]

    return condense


def document_sample(parsed: ParsedFile, limit: int = SAMPLE_CHARS) -> str:
    """The opening of the document, plus the first line of each later page
    (titles/headings), within `limit` characters."""
    texts = [page.text.strip() for page in parsed.pages if page.text.strip()]
    head_budget = int(limit * 0.8)
    head, used = [], 0
    for text in texts:
        if used >= head_budget:
            break
        head.append(text[: head_budget - used])
        used += len(head[-1])
    sample = "\n\n".join(head)
    later = [text.splitlines()[0] for text in texts[len(head):]]
    if later:
        sample += "\n\nLater sections: " + "; ".join(later)
    return sample[:limit]


class CorpusStore:
    def __init__(
        self,
        path: str | Path | None = None,
        describer: Describer | None = None,
        condenser: Condenser | None = None,
        *,
        max_chars: int | None = None,
        override: str | None = None,
        clock=time.time,
        log=None,
    ):
        self.path = Path(path or settings.corpus_file)
        self.describer = describer
        self.condenser = condenser
        self.max_chars = max_chars or settings.corpus_max_chars
        self.override = settings.corpus_description if override is None else override
        self.clock = clock
        self.log = log or (lambda line: None)
        self.progress = lambda event: None  # the API wires this to the web UI's progress stream
        self._lock = threading.Lock()
        self._cached: tuple[int, str] | None = None  # (file mtime, assembled description)

    # ---- the runtime read (the rewriter calls this on every rewrite) ---------

    def current(self) -> str:
        if self.override:
            return self.override
        try:
            mtime = self.path.stat().st_mtime_ns
        except OSError:
            return GENERIC_DESCRIPTION
        if self._cached is None or self._cached[0] != mtime:
            data = self._load()
            self._cached = (mtime, data.get("assembled") or GENERIC_DESCRIPTION)
        return self._cached[1]

    # ---- maintenance (ingestion) -----------------------------------------------

    def refresh(self, parsed_files: list[ParsedFile]) -> list[str]:
        """Bring descriptions in line with the parsed files. Calls the
        describer only for new/changed files or changed user descriptions.
        Returns warnings (mismatches, undescribed files) for the sync report."""
        if self.describer is None:
            raise RuntimeError("CorpusStore.refresh needs a describer")
        warnings: list[str] = []
        with self._lock:
            data = self._load()
            documents: dict = data["documents"]
            present = {parsed.source for parsed in parsed_files}
            for name in list(documents):
                if name not in present:
                    del documents[name]  # mirrors data/: deleted files drop out
            for parsed in parsed_files:
                entry = documents.get(parsed.source, {})
                if entry.get("digest") == parsed.digest and not entry.get("stale"):
                    continue
                self.log(f"[corpus] describing {parsed.source}…")
                self.progress({"file": parsed.source, "stage": "describing"})
                entry = self._describe(parsed, entry.get("user_description"))
                documents[parsed.source] = entry
                if entry["fits"] is False:
                    warnings.append(
                        f"{parsed.source}: your description doesn't match its content — "
                        f"{entry['note']} Using a content-based description; update it if needed."
                    )
                elif not entry["description"]:
                    warnings.append(f"{parsed.source}: no text yet, so no description")
            self._assemble(data)
            self._save(data)
        return warnings

    def set_user_description(self, name: str, text: str | None) -> None:
        """Record the user's "what this document is about"; it's reconciled
        on the next refresh (marked stale even if the file is unchanged)."""
        with self._lock:
            data = self._load()
            entry = data["documents"].setdefault(name, {})
            entry["user_description"] = (text or "").strip() or None
            entry["stale"] = True
            self._save(data)

    def entries(self) -> dict:
        return self._load()["documents"]

    # ---- internals -------------------------------------------------------------

    def _describe(self, parsed: ParsedFile, user_description: str | None) -> dict:
        entry = {
            "digest": parsed.digest,
            "user_description": user_description,
            "updated_at": self.clock(),
            "stale": False,
        }
        sample = document_sample(parsed)
        if not sample.strip():
            # Nothing to read yet (e.g. deferred scan): trust the user, unverified.
            return entry | {
                "description": user_description or "",
                "fits": None,
                "note": "not checked: no text extracted yet" if user_description else "",
            }
        result = self.describer(parsed.source, sample, user_description)
        return entry | {
            "description": result.description.strip(),
            "fits": result.user_description_fits if user_description else None,
            "note": result.note.strip(),
        }

    def _assemble(self, data: dict) -> None:
        lines = [
            f"{name}: {entry['description'].strip().rstrip('.')}"
            for name, entry in sorted(data["documents"].items())
            if entry.get("description")
        ]
        assembled = "; ".join(lines)
        if len(assembled) > self.max_chars:
            key = hashlib.sha256(assembled.encode()).hexdigest()
            cached = data.get("condensed") or {}
            if cached.get("key") != key:
                text = self.condenser(lines, self.max_chars) if self.condenser else ""
                cached = {"key": key, "text": text or assembled[: self.max_chars]}
                data["condensed"] = cached
            assembled = cached["text"]
        data["assembled"] = assembled

    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("version") == STORE_VERSION:
                return data
        except (OSError, ValueError):
            pass
        return {"version": STORE_VERSION, "documents": {}, "assembled": ""}

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic: a reader never sees half a file


def default_corpus_store() -> CorpusStore:
    """Production wiring: gpt-4o-mini (settings.grader_model) describes and
    condenses."""
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(model=settings.grader_model, temperature=0)
    return CorpusStore(
        describer=make_llm_describer(model), condenser=make_llm_condenser(model), log=print
    )
