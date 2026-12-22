"""Stage 5b tests — the parsing chain, page cache and local parsers, offline.

Test documents are GENERATED per test (fpdf2, python-docx, python-pptx, csv),
so no binary fixtures live in the repo. The cloud parser is a scripted fake;
OCR runs the real RapidOCR (its ONNX models ship with the package — offline).
"""

import csv
from pathlib import Path
from types import SimpleNamespace

import pdfplumber
import pytest
import urllib3
from docx import Document as DocxDocument
from fpdf import FPDF
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches
from unstructured_transform_client._generated.exceptions import ApiException

from app.rag.parsers import DocumentParser, ParsedPage
from app.rag.parsers.local import RapidOcrEngine, merge_ocr_lines
from app.rag.parsers.types import CloudAuthError, ParseError, RetryableParseError
from app.rag.parsers.unstructured import UnstructuredParser, elements_to_pages

# ---- generated documents ----------------------------------------------------


def text_pdf(path, pages=("Refund policy: customers may return items.",), table=True):
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for number, body in enumerate(pages):
        pdf.add_page()
        pdf.multi_cell(0, 8, body)
        if table and number == 0:
            pdf.ln(4)
            with pdf.table() as grid:
                for row in (("Plan", "Price"), ("Basic", "10"), ("Pro", "25")):
                    cells = grid.row()
                    for value in row:
                        cells.cell(value)
    pdf.output(str(path))
    return path


def scanned_pdf(path, text="Scanned page: refund within 30 days"):
    """A page that is ONLY an image — no text layer, like a scanner's output."""
    image = Image.new("RGB", (1400, 220), "white")
    ImageDraw.Draw(image).text((40, 70), text, fill="black", font=ImageFont.load_default(size=56))
    pdf = FPDF()
    pdf.add_page()
    pdf.image(image, x=10, y=20, w=190)
    pdf.output(str(path))
    return path


def make_docx(path):
    doc = DocxDocument()
    doc.add_paragraph("Intro: this handbook covers leave.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Leave type", "Days"
    table.cell(1, 0).text, table.cell(1, 1).text = "Casual", "12"
    doc.add_paragraph("Closing: contact HR for questions.")
    doc.save(path)
    return path


def make_pptx(path):
    deck = Presentation()
    first = deck.slides.add_slide(deck.slide_layouts[1])
    first.shapes.title.text = "Q3 targets"
    first.notes_slide.notes_text_frame.text = "Mention the north region."
    second = deck.slides.add_slide(deck.slide_layouts[5])
    second.shapes.title.text = "Regional split"
    table = second.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
    table.cell(0, 0).text, table.cell(0, 1).text = "Region", "Target"
    table.cell(1, 0).text, table.cell(1, 1).text = "North", "120"
    deck.save(path)
    return path


def make_csv(path, rows=45):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "dept"])
        for i in range(rows):
            writer.writerow([f"person{i}", "eng" if i % 2 else "hr"])
    return path


# ---- fakes ------------------------------------------------------------------


class FakeCloud:
    """Scripted Unstructured stand-in: each call pops an outcome ("ok" or an
    exception); records the page ranges it was asked for."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = []

    def parse(self, path, page_range=None):
        self.calls.append(page_range)
        outcome = self.script.pop(0) if self.script else "ok"
        if isinstance(outcome, Exception):
            raise outcome
        numbers = range(page_range[0], page_range[1] + 1) if page_range else [1]
        return [ParsedPage(n, f"cloud text for page {n}", "unstructured", "full") for n in numbers]


class Clock:
    def __init__(self):
        self.now = 1_000.0

    def __call__(self):
        return self.now


def make_parser(tmp_path, cloud=None, ocr=None, **kwargs):
    sleeps: list[float] = []
    clock = Clock()
    parser = DocumentParser(
        cache_dir=tmp_path / "cache", cloud=cloud, ocr=ocr, sleep=sleeps.append, clock=clock, **kwargs
    )
    return parser, sleeps, clock


def qualities(parsed):
    return [page.quality for page in parsed.pages]


# ---- local parsers ------------------------------------------------------------


def test_text_pdf_keeps_body_text_and_table_rows(tmp_path):
    parser, _, _ = make_parser(tmp_path)
    parsed = parser.parse(text_pdf(tmp_path / "policy.pdf"))

    page = parsed.pages[0]
    assert page.parser == "pdfplumber" and page.quality == "full"
    assert "Refund policy" in page.text
    assert "Plan | Price" in page.text and "Basic | 10" in page.text
    assert page.text.count("Basic") == 1  # table cells aren't read twice


def test_scanned_pdf_is_read_by_ocr(tmp_path):
    parser, _, _ = make_parser(tmp_path, ocr=RapidOcrEngine())
    parsed = parser.parse(scanned_pdf(tmp_path / "scan.pdf"))

    page = parsed.pages[0]
    assert page.parser == "ocr" and page.quality == "full"
    assert "refund within 30 days" in page.text.lower()


def test_scanned_page_whose_ocr_fails_is_deferred_not_dropped(tmp_path):
    parser, _, _ = make_parser(tmp_path, ocr=lambda image: "")
    parsed = parser.parse(scanned_pdf(tmp_path / "scan.pdf"))

    assert [(p.page, p.quality, p.text) for p in parsed.pages] == [(1, "deferred", "")]


def test_docx_keeps_document_order(tmp_path):
    parser, _, _ = make_parser(tmp_path)
    text = parser.parse(make_docx(tmp_path / "handbook.docx")).pages[0].text

    assert text.index("Intro") < text.index("Leave type | Days") < text.index("Closing")
    assert "Casual | 12" in text


def test_pptx_is_one_page_per_slide_with_tables_and_notes(tmp_path):
    parser, _, _ = make_parser(tmp_path)
    pages = parser.parse(make_pptx(tmp_path / "q3.pptx")).pages

    assert [p.page for p in pages] == [1, 2]
    assert "Q3 targets" in pages[0].text and "Speaker notes: Mention the north region." in pages[0].text
    assert "Region | Target" in pages[1].text and "North | 120" in pages[1].text


def test_csv_groups_rows_and_repeats_the_header(tmp_path):
    parser, _, _ = make_parser(tmp_path)
    pages = parser.parse(make_csv(tmp_path / "people.csv", rows=45)).pages

    assert len(pages) == 3  # 20 + 20 + 5 rows
    assert all(p.text.startswith("Columns: name | dept\n") for p in pages)
    assert "Row 2: person0 | hr" in pages[0].text
    assert "Row 46: person44 | hr" in pages[2].text


def test_old_doc_without_a_cloud_parser_is_deferred_with_a_warning(tmp_path):
    doc = tmp_path / "legacy.doc"
    doc.write_bytes(b"\xd0\xcf\x11\xe0 not really parseable locally")
    parser, _, _ = make_parser(tmp_path)
    parsed = parser.parse(doc)

    assert qualities(parsed) == ["deferred"]
    assert "UNSTRUCTURED_API_KEY" in parsed.warnings[0]


# ---- cloud first, with retries -------------------------------------------------


def test_cloud_result_is_full_and_never_requested_twice(tmp_path):
    cloud = FakeCloud()
    parser, _, _ = make_parser(tmp_path, cloud=cloud)
    pdf = text_pdf(tmp_path / "policy.pdf")

    first = parser.parse(pdf)
    second = parser.parse(pdf)

    assert [(p.parser, p.quality) for p in first.pages] == [("unstructured", "full")]
    assert second.from_cache and cloud.calls == [(1, 1)]


def test_rate_limits_are_retried_honouring_retry_after(tmp_path):
    cloud = FakeCloud(RetryableParseError("429", retry_after=2), RetryableParseError("429", retry_after=2))
    parser, sleeps, _ = make_parser(tmp_path, cloud=cloud)
    parsed = parser.parse(text_pdf(tmp_path / "policy.pdf"))

    assert sleeps == [2, 2]
    assert qualities(parsed) == ["full"]


def test_backoff_is_exponential_without_retry_after(tmp_path):
    cloud = FakeCloud(RetryableParseError("503"), RetryableParseError("503"))
    parser, sleeps, _ = make_parser(tmp_path, cloud=cloud)
    parser.parse(text_pdf(tmp_path / "policy.pdf"))

    assert sleeps == [1, 2]


def test_cloud_down_falls_back_to_local_as_degraded(tmp_path):
    cloud = FakeCloud(*[RetryableParseError("503")] * 10)
    parser, sleeps, _ = make_parser(tmp_path, cloud=cloud, max_retries=2)
    parsed = parser.parse(text_pdf(tmp_path / "policy.pdf"))

    assert len(sleeps) == 2  # retried max_retries times, then gave up
    assert [(p.parser, p.quality) for p in parsed.pages] == [("pdfplumber", "degraded")]
    assert "Plan | Price" in parsed.pages[0].text
    assert "cloud parser unavailable" in parsed.warnings[0]


def test_client_errors_are_not_retried(tmp_path):
    cloud = FakeCloud(ParseError("400 bad request"))
    parser, sleeps, _ = make_parser(tmp_path, cloud=cloud)
    parsed = parser.parse(text_pdf(tmp_path / "policy.pdf"))

    assert sleeps == []
    assert qualities(parsed) == ["degraded"]


def test_a_rejected_key_turns_the_cloud_off_but_pages_stay_degraded(tmp_path):
    """Seen live: a 401 on every file. One call, one warning, cloud OFF; the
    other files go straight to local — still `degraded`, so after the key is
    fixed and the process restarts, they're sent to the API and upgraded."""
    cloud = FakeCloud(CloudAuthError("401 bad key"))
    parser, sleeps, clock = make_parser(tmp_path, cloud=cloud)
    pdf = parser.parse(text_pdf(tmp_path / "policy.pdf"))
    deck = parser.parse(make_pptx(tmp_path / "q3.pptx"))

    assert cloud.calls == [(1, 1)] and sleeps == []  # not retried, not repeated per file
    assert "OFF until restart" in pdf.warnings[0] and deck.warnings == []
    assert qualities(pdf) == ["degraded"] and qualities(deck) == ["degraded", "degraded"]

    clock.now += 10_000  # restart with a working key
    restarted, _, _ = make_parser(tmp_path, cloud=FakeCloud())
    restarted.clock = clock
    assert qualities(restarted.parse(tmp_path / "policy.pdf")) == ["full"]


def test_degraded_pages_wait_for_the_interval_then_upgrade(tmp_path):
    cloud = FakeCloud(ParseError("down"))
    parser, _, clock = make_parser(tmp_path, cloud=cloud, retry_interval_s=600)
    pdf = text_pdf(tmp_path / "policy.pdf")
    assert qualities(parser.parse(pdf)) == ["degraded"]

    clock.now += 60
    early = parser.parse(pdf)  # inside the cooldown: cache only, no API call
    clock.now += 600
    later = parser.parse(pdf)  # cooldown over: the cloud is retried and succeeds

    assert early.from_cache and qualities(early) == ["degraded"]
    assert cloud.calls == [(1, 1), (1, 1)]
    assert [(p.parser, p.quality) for p in later.pages] == [("unstructured", "full")]


def test_progress_survives_a_failure_mid_document(tmp_path):
    """Batch 1 succeeds, batch 2 hits the rate limit: page 1 is kept from the
    cloud, pages 2–3 fall back locally, and the retry re-sends ONLY 2–3."""
    cloud = FakeCloud("ok", RetryableParseError("429"))
    parser, _, clock = make_parser(tmp_path, cloud=cloud, max_retries=0, pdf_batch_pages=1)
    pdf = text_pdf(tmp_path / "long.pdf", pages=("one", "two", "three"), table=False)

    first = parser.parse(pdf)
    assert [(p.page, p.parser, p.quality) for p in first.pages] == [
        (1, "unstructured", "full"), (2, "pdfplumber", "degraded"), (3, "pdfplumber", "degraded"),
    ]

    clock.now += 10_000
    retried = parser.parse(pdf)

    assert cloud.calls == [(1, 1), (2, 2), (2, 2), (3, 3)]
    assert qualities(retried) == ["full", "full", "full"]


def test_an_unchanged_file_is_never_parsed_again(tmp_path):
    calls = []

    def counting_ocr(image):
        calls.append(image)
        return "scanned words"

    parser, _, _ = make_parser(tmp_path, ocr=counting_ocr)
    pdf = scanned_pdf(tmp_path / "scan.pdf")
    parser.parse(pdf)
    again = parser.parse(pdf)

    assert len(calls) == 1 and again.from_cache


def test_old_doc_goes_to_the_cloud_when_configured(tmp_path):
    doc = tmp_path / "legacy.doc"
    doc.write_bytes(b"\xd0\xcf\x11\xe0 binary word")
    parser, _, _ = make_parser(tmp_path, cloud=FakeCloud())
    assert qualities(parser.parse(doc)) == ["full"]


def test_a_corrupt_cache_entry_is_just_a_miss(tmp_path):
    parser, _, _ = make_parser(tmp_path)
    pdf = text_pdf(tmp_path / "policy.pdf")
    parser.parse(pdf)
    for entry in (tmp_path / "cache").glob("*.json"):
        entry.write_text("{not json", encoding="utf-8")

    parsed = parser.parse(pdf)
    assert not parsed.from_cache and "Refund policy" in parsed.pages[0].text


# ---- Unstructured element mapping and OCR line merging -----------------------------


def test_elements_become_pages_with_tables_as_rows():
    elements = [
        {"type": "Title", "text": "Leave policy", "metadata": {"page_number": 1}},
        {
            "type": "Table",
            "text": "Type Days Casual 12",
            "metadata": {
                "page_number": 2,
                "text_as_html": "<table><tr><th>Type</th><th>Days</th></tr><tr><td>Casual</td><td>12</td></tr></table>",
            },
        },
    ]
    pages = elements_to_pages(elements)

    assert pages == {1: "Leave policy", 2: "Table:\nType | Days\nCasual | 12"}


def test_batch_relative_page_numbers_are_made_absolute():
    elements = [
        {"type": "NarrativeText", "text": "a", "metadata": {"page_number": 1}},
        {"type": "NarrativeText", "text": "b", "metadata": {"page_number": 2}},
    ]
    assert elements_to_pages(elements, page_range=(11, 12)) == {11: "a", 12: "b"}
    absolute = [dict(e, metadata={"page_number": n}) for e, n in zip(elements, (11, 12))]
    assert elements_to_pages(absolute, page_range=(11, 12)) == {11: "a", 12: "b"}


def test_ocr_segments_on_one_line_are_joined():
    segments = [
        [[[183, 44], [693, 43], [693, 93], [183, 94]], "page: refund within 30 days", 0.99],
        [[[20, 49], [182, 50], [181, 84], [20, 83]], "Scanned", 0.99],
        [[[20, 150], [300, 150], [300, 190], [20, 190]], "Second line", 0.99],
    ]
    assert merge_ocr_lines(segments) == "Scanned page: refund within 30 days\nSecond line"


# ---- the Transform cloud parser (fake TransformClient) ----------------------------


class FakeTransform:
    """Stands in for TransformClient: `parse.run` returns/raises scripted
    outcomes and records what was uploaded; `jobs.get` replays job states."""

    def __init__(self, run_outcome, job_states=()):
        self.run_outcome = run_outcome
        self.job_states = list(job_states)
        self.uploads = []
        self.parse = SimpleNamespace(run=self._run)
        self.jobs = SimpleNamespace(get=self._get)

    def _run(self, *, input, output, include, profile, wait_seconds):
        self.uploads.append(input)
        assert output == "elements" and include == ["table_html"]
        if isinstance(self.run_outcome, Exception):
            raise self.run_outcome
        return self.run_outcome

    def _get(self, job_id, *, output, include):
        return self.job_states.pop(0)


def element(page, text, kind="NarrativeText", html=None):
    return {"type": kind, "text": text, "metadata": {"page_number": page, "text_as_html": html}}


def transform_parser(fake, **kwargs):
    return UnstructuredParser("key", client=fake, sleep=lambda s: None, **kwargs)


def test_transform_pdf_batch_is_split_locally_and_renumbered(tmp_path):
    pdf = text_pdf(tmp_path / "long.pdf", pages=("one", "two", "three"), table=False)
    fake = FakeTransform(SimpleNamespace(elements=[element(1, "second page"), element(2, "third page")]))
    pages = transform_parser(fake).parse(pdf, page_range=(2, 3))

    name, content = fake.uploads[0]
    assert name == "long_p2-3.pdf"  # the filename matters: Transform checks the extension
    (tmp_path / "batch.pdf").write_bytes(content)
    with pdfplumber.open(tmp_path / "batch.pdf") as batch:
        assert [p.extract_text().strip() for p in batch.pages] == ["two", "three"]
    assert [(p.page, p.text, p.quality) for p in pages] == [(2, "second page", "full"), (3, "third page", "full")]


def test_transform_tables_come_back_as_rows():
    fake = FakeTransform(SimpleNamespace(elements=[
        element(1, "Plan Price Basic 10", kind="Table",
                html="<table><tr><th>Plan</th><th>Price</th></tr><tr><td>Basic</td><td>10</td></tr></table>"),
    ]))
    path = Path(__file__)  # any readable file; content isn't inspected by the fake
    pages = transform_parser(fake).parse(path)
    assert pages[0].text == "Table:\nPlan | Price\nBasic | 10"


def test_a_long_transform_job_is_polled_until_complete():
    done = SimpleNamespace(elements=[element(1, "finished text")])
    fake = FakeTransform(
        SimpleNamespace(id="job-1", status="processing"),
        job_states=[SimpleNamespace(status="processing", result=None),
                    SimpleNamespace(status="completed", result=done)],
    )
    pages = transform_parser(fake).parse(Path(__file__))
    assert pages[0].text == "finished text"


def test_a_failed_transform_job_is_a_parse_error():
    fake = FakeTransform(
        SimpleNamespace(id="job-1", status="processing"),
        job_states=[SimpleNamespace(status="failed", result=None, error=SimpleNamespace(message="corrupt file"))],
    )
    with pytest.raises(ParseError, match="corrupt file"):
        transform_parser(fake).parse(Path(__file__))


def api_error(status, retry_after=None):
    exc = ApiException(status=status, reason="error", body='{"detail": "x"}')
    exc.headers = {"Retry-After": retry_after} if retry_after else None
    return exc


@pytest.mark.parametrize(
    ("error", "expected", "retry_after"),
    [
        (api_error(401), CloudAuthError, None),
        (api_error(403), CloudAuthError, None),
        (api_error(429, "7"), RetryableParseError, 7.0),
        (api_error(503), RetryableParseError, None),
        (urllib3.exceptions.NewConnectionError(None, "refused"), RetryableParseError, None),
    ],
)
def test_transform_errors_are_classified_for_the_retry_policy(error, expected, retry_after):
    with pytest.raises(expected) as caught:
        transform_parser(FakeTransform(error)).parse(Path(__file__))
    if retry_after is not None:
        assert caught.value.retry_after == retry_after


def test_a_client_error_is_not_retryable():
    with pytest.raises(ParseError) as caught:
        transform_parser(FakeTransform(api_error(400))).parse(Path(__file__))
    assert not isinstance(caught.value, RetryableParseError)


def test_the_dashboard_url_is_accepted_as_shown():
    parser = UnstructuredParser("key", server_url="https://transform.unstructured.io/api/v2")
    assert parser.client._server_url == "https://transform.unstructured.io"


def test_cloud_parsing_prints_progress_per_batch(tmp_path):
    """Seen live: a 19-page PDF parsed silently for a minute after startup,
    which looked like a hang."""
    lines = []
    parser = DocumentParser(cache_dir=tmp_path / "cache", cloud=FakeCloud(), pdf_batch_pages=2, log=lines.append)
    parser.parse(text_pdf(tmp_path / "long.pdf", pages=("one", "two", "three"), table=False))

    assert lines[0] == "[parse] long.pdf: pages 1–2 of 3 → Unstructured…"
    assert lines[1].startswith("[parse] long.pdf: pages 1–2 done (")
    assert lines[2] == "[parse] long.pdf: pages 3–3 of 3 → Unstructured…"


def test_cloud_parsing_reports_structured_progress_for_the_web_ui(tmp_path):
    events = []
    parser = DocumentParser(cache_dir=tmp_path / "cache", cloud=FakeCloud(), pdf_batch_pages=2, progress=events.append)
    parser.parse(text_pdf(tmp_path / "long.pdf", pages=("one", "two", "three"), table=False))

    assert [(e["done"], e["total"]) for e in events] == [(0, 3), (2, 3), (3, 3), (3, 3)]
    assert {e["file"] for e in events} == {"long.pdf"} and {e["stage"] for e in events} == {"parsing"}


def test_local_parsing_reports_start_and_end(tmp_path):
    events = []
    parser, _, _ = make_parser(tmp_path)
    parser.progress = events.append  # the API sets it after construction
    notes = make_docx(tmp_path / "notes.docx")  # once: a .docx stores its save time, so a second one can differ
    parser.parse(notes)
    parser.parse(notes)  # cached: no parsing, no progress

    assert [(e["file"], e["done"], e["total"]) for e in events] == [("notes.docx", 0, 1), ("notes.docx", 1, 1)]
