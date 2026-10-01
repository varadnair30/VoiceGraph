"""Unstructured cloud parser — Unstructured TRANSFORM (transform.unstructured.io).

Why Transform: current Unstructured dashboard keys belong to Transform. The
older Partition API (api.unstructuredapp.io, `unstructured-client`) answered
a dashboard key with 401 on every file (seen live) — different product,
different credentials.

Transform returns layout-aware ELEMENTS (Title, NarrativeText, Table, ...)
with metadata.page_number when asked for `output="elements"`, plus each
table's HTML with `include=["table_html"]`. Elements are grouped back into
pages and tables become "a | b | c" rows — the same shape the local parsers
produce, so chunks look alike whichever parser made them.

PDF BATCHES: Transform has no page-range option, so for a page range the PDF
is split LOCALLY (pypdfium2, already installed with pdfplumber) into a small
PDF holding just those pages, sent as e.g. "policy_p11-20.pdf". The chain
saves each finished batch, so a failure on page 40 doesn't lose pages 1–39.
The batch's page numbers come back relative (1..n) and are made absolute.

LONG JOBS: parse.run waits up to `wait_seconds`; if the job isn't done by
then, Transform returns a job id instead of a result, and it is polled via
jobs.get until it completes, fails, or `max_wait_seconds` passes (then it's
treated as retryable — a later sync tries again).

Errors are classified for the chain's retry policy:
  429 / 5xx / network failure  -> RetryableParseError (with Retry-After if sent)
  401 / 403 (bad credentials)  -> CloudAuthError: the chain turns the cloud OFF
                                  until restart — a wrong key won't fix itself
  any other HTTP error         -> ParseError (retrying won't help)
The SDK's own retries are OFF (max_attempts=1), so the chain's policy is the
only one — one place to reason about, and testable with a fake.
"""

import io
import time
from html.parser import HTMLParser
from pathlib import Path

import pypdfium2
import urllib3
from unstructured_transform_client import RetryConfig, TransformClient
from unstructured_transform_client._generated.exceptions import ApiException

from app.rag.parsers.local import rows_to_text
from app.rag.parsers.types import CloudAuthError, ParsedPage, ParseError, RetryableParseError

DEFAULT_SERVER = "https://transform.unstructured.io"
DONE = {"completed", "completed_with_warnings"}
FAILED = {"failed", "cancelled"}


class _TableRows(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows: list[list[str]] = []
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            if not self.rows:
                self.rows.append([])
            self.rows[-1].append("".join(self._cell))
            self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def html_table_to_rows(html: str) -> list[list[str]]:
    parser = _TableRows()
    parser.feed(html)
    return parser.rows


def _as_dict(element) -> dict:
    return element if isinstance(element, dict) else element.model_dump()


def elements_to_pages(elements: list, page_range: tuple[int, int] | None = None) -> dict[int, str]:
    """Group elements (dicts or SDK models) into {page_number: text}.

    With `page_range`, page numbers are made ABSOLUTE: if the answer numbers
    pages relative to the batch (1..n) rather than the document, they're
    shifted by the batch start. Keeps citations right either way."""
    by_page: dict[int, list[str]] = {}
    for element in map(_as_dict, elements):
        metadata = element.get("metadata") or {}
        page = int(metadata.get("page_number") or 1)
        if element.get("type") == "Table" and metadata.get("text_as_html"):
            text = rows_to_text(html_table_to_rows(metadata["text_as_html"]))
        else:
            text = (element.get("text") or "").strip()
        if text:
            by_page.setdefault(page, []).append(text)
    if page_range is not None:
        start, end = page_range
        pages = set(by_page)
        if pages and not pages <= set(range(start, end + 1)) and pages <= set(range(1, end - start + 2)):
            by_page = {page + start - 1: parts for page, parts in by_page.items()}
    return {page: "\n\n".join(parts) for page, parts in by_page.items()}


def pdf_pages_as_file(path: Path, page_range: tuple[int, int]) -> tuple[str, bytes]:
    """A new PDF holding only pages start..end (1-based, inclusive)."""
    start, end = page_range
    source = pypdfium2.PdfDocument(path)
    batch = pypdfium2.PdfDocument.new()
    try:
        batch.import_pages(source, pages=list(range(start - 1, end)))
        buffer = io.BytesIO()
        batch.save(buffer)
    finally:
        batch.close()
        source.close()
    return f"{path.stem}_p{start}-{end}.pdf", buffer.getvalue()


def _retry_after(headers) -> float | None:
    try:
        return float((headers or {}).get("Retry-After", ""))
    except (TypeError, ValueError):
        return None


def _status(value) -> str:
    return str(getattr(value, "value", value) or "").lower()


class UnstructuredParser:
    name = "unstructured"

    def __init__(
        self,
        api_key: str,
        server_url: str = "",
        profile: str = "",
        client=None,
        *,
        wait_seconds: int = 60,
        max_wait_seconds: float = 600,
        poll_seconds: float = 3,
        sleep=time.sleep,
        clock=time.monotonic,
    ):
        server = (server_url or DEFAULT_SERVER).rstrip("/")
        # The dashboard shows ".../api/v2"; the SDK wants the bare host.
        server = server.removesuffix("/api/v2")
        self.client = client or TransformClient(
            api_key=api_key, server_url=server, retries=RetryConfig(max_attempts=1)
        )
        self.profile = profile or None
        self.wait_seconds = wait_seconds
        self.max_wait_seconds = max_wait_seconds
        self.poll_seconds = poll_seconds
        self.sleep = sleep
        self.clock = clock

    def parse(self, path: Path, page_range: tuple[int, int] | None = None) -> list[ParsedPage]:
        path = Path(path)
        if page_range is not None and path.suffix.lower() == ".pdf":
            upload = pdf_pages_as_file(path, page_range)
        else:
            upload = (path.name, path.read_bytes())
        try:
            result = self.client.parse.run(
                input=upload,
                output="elements",
                include=["table_html"],
                profile=self.profile,
                wait_seconds=self.wait_seconds,
            )
            result = self._finished(result)
        except ApiException as exc:
            status = exc.status or 0
            if status in (401, 403):
                raise CloudAuthError(
                    f"Unstructured rejected the key ({status}) — check UNSTRUCTURED_API_KEY "
                    "(and UNSTRUCTURED_API_URL) against your dashboard"
                ) from exc
            if status == 429 or status >= 500:
                raise RetryableParseError(f"Unstructured {status}", _retry_after(exc.headers)) from exc
            raise ParseError(f"Unstructured {status}: {str(exc.body or exc.reason)[:200]}") from exc
        except (urllib3.exceptions.HTTPError, OSError) as exc:
            raise RetryableParseError(f"Unstructured unreachable: {type(exc).__name__}") from exc

        texts = elements_to_pages(result.elements or [], page_range)
        numbers = range(page_range[0], page_range[1] + 1) if page_range else (sorted(texts) or [1])
        # A page with no elements is genuinely empty (Transform already OCRs
        # scans): full, no text, no chunks.
        return [ParsedPage(n, texts.get(n, ""), self.name, "full") for n in numbers]

    def _finished(self, result):
        """A ParseResult as-is; a still-running job is polled until done."""
        if hasattr(result, "elements"):
            return result
        job_id = result.id
        deadline = self.clock() + self.max_wait_seconds
        while self.clock() < deadline:
            self.sleep(self.poll_seconds)
            job = self.client.jobs.get(job_id, output="elements", include=["table_html"])
            status = _status(job.status)
            if status in DONE and job.result is not None:
                return job.result
            if status in FAILED:
                message = getattr(job.error, "message", None) or status
                raise ParseError(f"Unstructured job {status}: {message}")
        raise RetryableParseError(f"Unstructured job still running after {self.max_wait_seconds:.0f}s")
