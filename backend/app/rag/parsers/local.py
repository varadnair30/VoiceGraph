"""Local parsers — no network, no API key, always available.

  PDF   pdfplumber: page text + tables (written as "a | b | c" rows, so the
        structure survives chunking); a page with NO text layer (a scan) is
        rendered at `dpi` and read by RapidOCR; if that yields nothing too,
        the page is `deferred`.
  DOCX  python-docx: paragraphs and tables, in document order.
  PPTX  python-pptx: one page per slide — text frames, tables, speaker notes.
  CSV   the csv module: rows grouped `CSV_ROWS_PER_PAGE` at a time, with the
        header repeated in EVERY group so each chunk is self-describing.
  MD/TXT plain read.
  DOC   (old binary Word) — no local parser; UnsupportedLocally.

Why pdfplumber over PyMuPDF: MIT licence (PyMuPDF is AGPL), configurable
table extraction that also handles borderless tables. It's slower, which
doesn't matter for a fallback path.

Why RapidOCR: pip-only (ONNX models ship with the package — no Windows
installer), good on clean printed English. It returns text in segments,
sometimes several per visual line; `merge_ocr_lines` rejoins them.
"""

import csv
from pathlib import Path

import numpy as np
import pdfplumber
from docx import Document as DocxDocument
from docx.table import Table as DocxTable
from pptx import Presentation

from app.rag.parsers.types import ParsedPage, UnsupportedLocally

CSV_ROWS_PER_PAGE = 20


def rows_to_text(rows: list[list]) -> str:
    """Table rows -> "Table:\\n a | b | c" lines. Empty rows are dropped."""
    lines = []
    for row in rows:
        cells = [" ".join(str(cell or "").split()) for cell in row]
        if any(cells):
            lines.append(" | ".join(cells))
    return "Table:\n" + "\n".join(lines) if lines else ""


def merge_ocr_lines(segments: list) -> str:
    """RapidOCR segments [box, text, score] -> lines of text in reading order.
    Segments whose vertical centres are within half a line height of each
    other are the same visual line; they're joined left to right."""
    items = []
    for box, text, _score in segments:
        ys = [point[1] for point in box]
        xs = [point[0] for point in box]
        items.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), min(xs), text))
    items.sort()
    lines: list[list] = []
    for centre, height, x, text in items:
        if lines and abs(centre - lines[-1][0]) <= max(height, lines[-1][1]) / 2:
            lines[-1][2].append((x, text))
        else:
            lines.append([centre, height, [(x, text)]])
    return "\n".join(" ".join(text for _, text in sorted(parts)) for _, _, parts in lines)


class RapidOcrEngine:
    """PIL image -> text. The ONNX models load on first use (~1s), once."""

    def __init__(self):
        self._engine = None

    def __call__(self, image) -> str:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        segments, _ = self._engine(np.array(image.convert("RGB")))
        return merge_ocr_lines(segments or [])


def parse_pdf(path: Path, ocr=None, dpi: int = 200, only_pages: set[int] | None = None) -> list[ParsedPage]:
    pages = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            if only_pages is not None and number not in only_pages:
                continue
            try:
                tables = page.find_tables()
                body = page
                for table in tables:  # don't read table cells twice
                    body = body.outside_bbox(table.bbox, strict=False)
                parts = [(body.extract_text() or "").strip()]
                parts += [rows_to_text(table.extract()) for table in tables]
                text = "\n\n".join(part for part in parts if part)
                if text:
                    pages.append(ParsedPage(number, text, "pdfplumber", "full"))
                    continue
                # No text layer: a scanned page. Render it and OCR it.
                ocr_text = ocr(page.to_image(resolution=dpi).original).strip() if ocr else ""
                if ocr_text:
                    pages.append(ParsedPage(number, ocr_text, "ocr", "full"))
                else:
                    pages.append(ParsedPage(number, "", "none", "deferred"))
            except Exception:  # noqa: BLE001 — one bad page must not sink the document
                pages.append(ParsedPage(number, "", "none", "deferred"))
    return pages


def count_pdf_pages(path: Path) -> int:
    with pdfplumber.open(path) as pdf:
        return len(pdf.pages)


def parse_docx(path: Path) -> list[ParsedPage]:
    parts = []
    for block in DocxDocument(path).iter_inner_content():  # paragraphs and tables, in order
        if isinstance(block, DocxTable):
            parts.append(rows_to_text([[cell.text for cell in row.cells] for row in block.rows]))
        elif block.text.strip():
            parts.append(block.text.strip())
    text = "\n\n".join(part for part in parts if part)
    return [ParsedPage(1, text, "docx", "full" if text else "deferred")]


def _shape_texts(shapes) -> list[str]:
    texts = []
    for shape in shapes:
        if shape.shape_type == 6:  # group shape: recurse into its children
            texts += _shape_texts(shape.shapes)
        elif getattr(shape, "has_table", False) and shape.has_table:
            rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
            texts.append(rows_to_text(rows))
        elif getattr(shape, "has_text_frame", False) and shape.has_text_frame:
            if shape.text_frame.text.strip():
                texts.append(shape.text_frame.text.strip())
    return texts


def parse_pptx(path: Path) -> list[ParsedPage]:
    pages = []
    for number, slide in enumerate(Presentation(path).slides, start=1):
        parts = _shape_texts(slide.shapes)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            parts.append("Speaker notes: " + slide.notes_slide.notes_text_frame.text.strip())
        text = "\n\n".join(part for part in parts if part)
        # A slide that's only a picture has no text: deferred (the cloud parser can OCR it).
        pages.append(ParsedPage(number, text, "pptx", "full" if text else "deferred"))
    return pages


def parse_csv(path: Path) -> list[ParsedPage]:
    raw = path.read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw.decode("latin-1")
    rows = [row for row in csv.reader(content.splitlines()) if any(cell.strip() for cell in row)]
    if not rows:
        return [ParsedPage(1, "", "csv", "deferred")]
    header, body = rows[0], rows[1:]
    columns = "Columns: " + " | ".join(header)
    pages = []
    for group, start in enumerate(range(0, len(body), CSV_ROWS_PER_PAGE), start=1):
        lines = [
            f"Row {start + offset + 2}: " + " | ".join(row)  # +2: 1-based, after the header line
            for offset, row in enumerate(body[start : start + CSV_ROWS_PER_PAGE])
        ]
        pages.append(ParsedPage(group, columns + "\n" + "\n".join(lines), "csv", "full"))
    return pages or [ParsedPage(1, columns, "csv", "full")]


def parse_text(path: Path) -> list[ParsedPage]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return [ParsedPage(1, text, "text", "full" if text else "deferred")]


def parse_locally(path: Path, ocr=None, dpi: int = 200, only_pages: set[int] | None = None) -> list[ParsedPage]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path, ocr, dpi, only_pages)
    if suffix == ".docx":
        return parse_docx(path)
    if suffix == ".pptx":
        return parse_pptx(path)
    if suffix == ".csv":
        return parse_csv(path)
    if suffix in {".md", ".txt"}:
        return parse_text(path)
    raise UnsupportedLocally(f"no local parser for {suffix} files")
