"""The parsing chain: cloud first, local fallback, nothing lost, nothing re-paid.

    PDF/DOCX/PPTX/DOC:  Unstructured API (if UNSTRUCTURED_API_KEY is set)
                          -> retry 429/5xx with backoff, honouring Retry-After
                          -> local fallback (pdfplumber + RapidOCR / python-docx /
                             python-pptx), marked `degraded`
                          -> `deferred` when nothing produced text
    CSV/MD/TXT:         local only (exact and free — a cloud parser adds nothing)
    No API key:         local for everything, and local results count as `full`

PAGE CACHE (one JSON per file CONTENT hash, under settings.parse_cache_dir):
  - An unchanged file is never parsed again: no repeated API cost, no
    repeated OCR. (Before this, any change in data/ re-read every file.)
  - PDFs go to the cloud in batches of `pdf_batch_pages`, and the cache is
    saved after EACH batch: a rate limit or crash on page 40 keeps 1–39.
  - Pages that aren't `full` (degraded/deferred) are retried on later syncs
    — at most once per `retry_interval_s` per file, so a down API isn't
    hammered. When the cloud succeeds, the page text changes, its chunk IDs
    change, and the incremental sync swaps the chunks automatically.
  - Renaming a file costs nothing (same content, same hash).

BAD CREDENTIALS (401/403) switch the cloud OFF for this parser's lifetime,
with one warning. Local results still count as `degraded` — the cloud is
CONFIGURED, just not usable — so after the key is fixed and the process
restarts, those pages go back to the API and are upgraded.
"""

import hashlib
import json
import os
import time
from pathlib import Path

from app.rag.parsers.local import count_pdf_pages, parse_locally
from app.rag.parsers.types import (
    CloudAuthError,
    ParsedFile,
    ParsedPage,
    ParseError,
    RetryableParseError,
    UnsupportedLocally,
)

CLOUD_FORMATS = {".pdf", ".docx", ".pptx", ".doc"}
SUPPORTED_SUFFIXES = CLOUD_FORMATS | {".csv", ".md", ".txt"}
CACHE_VERSION = 1


def _batches(numbers: list[int], size: int) -> list[list[int]]:
    """Consecutive runs of page numbers, each at most `size` long (a page
    range must be contiguous for the API)."""
    batches: list[list[int]] = []
    for number in numbers:
        if batches and number == batches[-1][-1] + 1 and len(batches[-1]) < size:
            batches[-1].append(number)
        else:
            batches.append([number])
    return batches


class DocumentParser:
    def __init__(
        self,
        cache_dir: str | Path | None = None,
        cloud=None,
        ocr=None,
        *,
        max_retries: int = 3,
        retry_interval_s: float = 600,
        pdf_batch_pages: int = 10,
        ocr_dpi: int = 200,
        sleep=time.sleep,
        clock=time.time,
        log=None,
        progress=None,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        # Structured progress for the web UI (app/api/progress.py): pages done
        # out of the total, per file. Settable later — the API wires it up.
        self.progress = progress or (lambda event: None)
        # Progress lines for slow work (cloud parsing can take minutes for a
        # long PDF) — a silent minute after startup looks like a hang.
        self.log = log or (lambda line: None)
        self.cloud = cloud
        self.ocr = ocr
        self.max_retries = max_retries
        self.retry_interval_s = retry_interval_s
        self.pdf_batch_pages = pdf_batch_pages
        self.ocr_dpi = ocr_dpi
        self.sleep = sleep
        self.clock = clock
        self.cloud_disabled: str | None = None  # reason, once credentials were rejected

    # ---- public -----------------------------------------------------------

    def parse(self, path: Path) -> ParsedFile:
        path = Path(path)
        suffix = path.suffix.lower()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cached = self._load(digest)
        cloud_preferred = self.cloud is not None and suffix in CLOUD_FORMATS
        use_cloud = cloud_preferred and self.cloud_disabled is None

        if cached is not None:
            pages, attempted_at = cached
            complete = all(page.quality == "full" for page in pages.values())
            due = self.clock() - attempted_at >= self.retry_interval_s
            if complete or not use_cloud or not due:
                return ParsedFile(path.name, self._ordered(pages), from_cache=True, digest=digest)
        else:
            pages = {}

        warnings: list[str] = []
        total = self._page_total(path, suffix)
        self._report(path, sum(page.quality == "full" for page in pages.values()), total)
        if use_cloud:
            pages, cloud_error = self._cloud(path, suffix, digest, pages)
            if cloud_error:
                warnings.append(f"{path.name}: cloud parser unavailable ({cloud_error}) — local fallback")
                pages = self._fill_locally(path, suffix, pages, warnings, degraded=True)
        else:
            pages = self._fill_locally(path, suffix, pages, warnings, degraded=cloud_preferred)

        self._save(digest, path.name, pages)
        self._report(path, total, total)
        result = ParsedFile(path.name, self._ordered(pages), warnings, digest=digest)
        if not result.pages:
            result.pages = [ParsedPage(1, "", "none", "deferred")]
        return result

    def cached(self, path: Path) -> ParsedFile | None:
        """What the cache knows about this file version, without parsing it
        (None if it hasn't been parsed yet) — for listing document status."""
        path = Path(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cached = self._load(digest)
        if cached is None:
            return None
        return ParsedFile(path.name, self._ordered(cached[0]), from_cache=True, digest=digest)

    # ---- cloud --------------------------------------------------------------

    def _cloud(self, path, suffix, digest, pages: dict[int, ParsedPage]):
        """Upgrade every non-full page via the cloud. Returns (pages, error or None)."""
        try:
            return self._cloud_pages(path, suffix, digest, pages)
        except CloudAuthError as exc:
            self.cloud_disabled = str(exc)
            return pages, f"{exc}; cloud parsing is OFF until restart"

    def _cloud_pages(self, path, suffix, digest, pages: dict[int, ParsedPage]):
        if suffix != ".pdf":
            self.log(f"[parse] {path.name}: sending to Unstructured…")
            started = time.monotonic()
            try:
                fresh = self._with_retries(lambda: self.cloud.parse(path))
            except CloudAuthError:
                raise
            except ParseError as exc:
                return pages, str(exc)
            self.log(f"[parse] {path.name}: done ({time.monotonic() - started:.0f}s)")
            return {page.page: page for page in fresh}, None

        total = count_pdf_pages(path)
        todo = [n for n in range(1, total + 1) if n not in pages or pages[n].quality != "full"]
        for batch in _batches(todo, self.pdf_batch_pages):
            page_range = (batch[0], batch[-1])
            self.log(f"[parse] {path.name}: pages {page_range[0]}–{page_range[1]} of {total} → Unstructured…")
            started = time.monotonic()
            try:
                fresh = self._with_retries(lambda: self.cloud.parse(path, page_range=page_range))
            except CloudAuthError:
                raise
            except ParseError as exc:
                return pages, str(exc)
            pages.update({page.page: page for page in fresh if page_range[0] <= page.page <= page_range[1]})
            self.log(f"[parse] {path.name}: pages {page_range[0]}–{page_range[1]} done ({time.monotonic() - started:.0f}s)")
            self._report(path, sum(page.quality == "full" for page in pages.values()), total)
            self._save(digest, path.name, pages)  # progress survives a failure on the next batch
        return pages, None

    @staticmethod
    def _page_total(path: Path, suffix: str) -> int:
        """For progress only: a PDF that can't be opened fails where it always
        did (in the parsers), not here."""
        if suffix != ".pdf":
            return 1
        try:
            return max(count_pdf_pages(path), 1)
        except Exception:  # noqa: BLE001
            return 1

    def _report(self, path: Path, done: int, total: int) -> None:
        self.progress({"file": path.name, "stage": "parsing", "done": min(done, total), "total": total})

    def _with_retries(self, call):
        for attempt in range(self.max_retries + 1):
            try:
                return call()
            except RetryableParseError as exc:
                if attempt == self.max_retries:
                    raise
                wait = exc.retry_after if exc.retry_after is not None else 2**attempt
                self.sleep(min(wait, 60))

    # ---- local --------------------------------------------------------------

    def _fill_locally(self, path, suffix, pages, warnings, *, degraded: bool):
        """Parse locally the pages that have no full result yet."""
        missing = None
        if suffix == ".pdf" and pages:
            missing = {n for n, page in pages.items() if page.quality != "full"}
            missing |= set(range(1, count_pdf_pages(path) + 1)) - set(pages)
        try:
            local = parse_locally(path, self.ocr, self.ocr_dpi, only_pages=missing)
        except UnsupportedLocally as exc:
            warnings.append(f"{path.name}: {exc} — needs UNSTRUCTURED_API_KEY; deferred")
            return pages or {1: ParsedPage(1, "", "none", "deferred")}
        for page in local:
            if page.page in pages and pages[page.page].quality == "full":
                continue
            quality = "degraded" if degraded and page.quality == "full" else page.quality
            pages[page.page] = ParsedPage(page.page, page.text, page.parser, quality)
        return pages

    # ---- cache --------------------------------------------------------------

    @staticmethod
    def _ordered(pages: dict[int, ParsedPage]) -> list[ParsedPage]:
        return [pages[n] for n in sorted(pages)]

    def _cache_path(self, digest: str) -> Path | None:
        return self.cache_dir / f"{digest}.json" if self.cache_dir else None

    def _load(self, digest: str):
        path = self._cache_path(digest)
        if path is None or not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # a corrupt cache entry is just a cache miss
        if data.get("version") != CACHE_VERSION:
            return None
        pages = {p["page"]: ParsedPage(p["page"], p["text"], p["parser"], p["quality"]) for p in data["pages"]}
        return pages, data["attempted_at"]

    def _save(self, digest: str, name: str, pages: dict[int, ParsedPage]) -> None:
        path = self._cache_path(digest)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": CACHE_VERSION,
            "file": name,
            "attempted_at": self.clock(),
            "pages": [vars(page) for page in self._ordered(pages)],
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)  # atomic: a crash mid-write never leaves a half file


def default_document_parser() -> DocumentParser:
    """Production wiring from settings: Unstructured when a key is set, then
    pdfplumber + RapidOCR; cached under settings.parse_cache_dir."""
    from app.config import settings
    from app.rag.parsers.local import RapidOcrEngine
    from app.rag.parsers.unstructured import UnstructuredParser

    cloud = None
    if settings.unstructured_api_key:
        cloud = UnstructuredParser(
            settings.unstructured_api_key, settings.unstructured_api_url, settings.unstructured_profile
        )
    return DocumentParser(
        cache_dir=settings.parse_cache_dir,
        cloud=cloud,
        ocr=RapidOcrEngine(),
        log=print,
        max_retries=settings.parse_max_retries,
        retry_interval_s=settings.parse_retry_minutes * 60,
        ocr_dpi=settings.ocr_dpi,
    )
