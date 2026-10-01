"""Shared types for the parsing chain.

Every parser returns pages; every page records WHO produced it and HOW good
the result is, so nothing degrades or disappears silently:

  quality "full"      the preferred parser for this format produced it
                      (Unstructured when configured; the local parser for
                      formats where local IS the best option — CSV/MD/TXT,
                      or everything when no API key is set)
  quality "degraded"  a local fallback produced it because the preferred
                      (cloud) parser failed — retried on later syncs
  quality "deferred"  no text yet (e.g. a scanned page whose OCR failed, an
                      old .doc with no cloud parser) — not searchable, retried
                      later when a better parser is available, and REPORTED
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ParsedPage:
    page: int  # 1-based: PDF page, slide number, CSV row group; 1 for whole documents
    text: str
    parser: str  # "unstructured" | "pdfplumber" | "ocr" | "docx" | "pptx" | "csv" | "text" | "none"
    quality: str  # "full" | "degraded" | "deferred"


@dataclass
class ParsedFile:
    source: str  # file name, as cited
    pages: list[ParsedPage]
    warnings: list[str] = field(default_factory=list)
    from_cache: bool = False
    digest: str = ""  # sha256 of the file's bytes — identifies this VERSION of the file


class ParseError(Exception):
    """A parser couldn't handle this file. Not worth retrying (e.g. 4xx)."""


class RetryableParseError(ParseError):
    """Rate limited, server error or network failure — worth retrying."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class CloudAuthError(ParseError):
    """The cloud parser rejected our credentials (401/403). Retrying can't fix
    it — the chain switches the cloud off until restart and says so once."""


class UnsupportedLocally(ParseError):
    """No local parser exists for this format (e.g. old binary .doc)."""
