"""Document parsing: Unstructured API -> local (pdfplumber + RapidOCR, python-docx,
python-pptx, csv) -> deferred, with a per-file page cache. See chain.py."""

from app.rag.parsers.chain import SUPPORTED_SUFFIXES, DocumentParser, default_document_parser
from app.rag.parsers.types import ParsedFile, ParsedPage

__all__ = [
    "SUPPORTED_SUFFIXES",
    "DocumentParser",
    "ParsedFile",
    "ParsedPage",
    "default_document_parser",
]
