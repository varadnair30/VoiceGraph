"""Document management — upload, list, describe, delete.

Shared by the API (POST/GET/PUT/DELETE /documents) and chat.py (/about), so
both follow the same rules. Every change ends in a FORCED sync, which:
parses the file (cloud -> local -> deferred, cached), embeds only new chunks,
removes stale ones, and (re)reconciles the corpus description — so a
response already carries the parse status and the reconciled description,
including any "your description doesn't match" warning.

Safety (the API has no auth yet; it's localhost-only by default):
  - file names are reduced to a bare, safe name — "../../x.pdf" or
    "C:\\\\Windows\\\\x.pdf" becomes "x.pdf" — and the final path is checked to
    be inside data/, so an upload can never write outside it;
  - only supported extensions (415 otherwise) and at most max_upload_mb (413);
  - files are written to a temp name and renamed into place, so a sync
    running meanwhile never reads a half-written file.
Re-uploading an existing name replaces the file; the user's description is
kept unless a new one is given.
"""

import os
import re
import uuid
from collections.abc import Callable
from pathlib import Path, PurePosixPath, PureWindowsPath

from app.rag.corpus import CorpusStore
from app.rag.parsers import SUPPORTED_SUFFIXES, DocumentParser


class DocumentError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def parse_about_command(rest: str) -> tuple[str, str | None]:
    """chat.py's `/about <file> <text>` -> (file, text or None).
    Quote names that contain spaces: /about "my offer.pdf" HR letter."""
    rest = rest.strip()
    if rest and rest[0] in "\"'":
        quote = rest[0]
        end = rest.find(quote, 1)
        if end > 0:
            return rest[1:end], (rest[end + 1 :].strip() or None)
    name, _, text = rest.partition(" ")
    return name, (text.strip() or None)


def safe_name(filename: str) -> str:
    """The bare file name, without any directory part, with unusual
    characters replaced. Raises for names that are empty or hidden."""
    name = PureWindowsPath(PurePosixPath(filename or "").name).name
    name = re.sub(r"[^\w\-. ()]+", "_", name).strip(" .")
    if not name or name.startswith("."):
        raise DocumentError(400, "bad_filename", f"Not a usable file name: {filename!r}")
    return name


class DocumentService:
    def __init__(
        self,
        data_dir: str | Path,
        sync: Callable[[bool], dict | None],
        parser: DocumentParser,
        corpus: CorpusStore | None = None,
        max_bytes: int = 25 * 1024 * 1024,
    ):
        self.data_dir = Path(data_dir)
        self.sync = sync
        self.parser = parser
        self.corpus = corpus
        self.max_bytes = max_bytes

    # ---- reads -------------------------------------------------------------

    def list_all(self) -> list[dict]:
        return [self.info(path) for path in self._files()]

    def resolve(self, name: str) -> Path:
        """The file in data/ called `name` (exact, else case-insensitive)."""
        files = self._files()
        for path in files:
            if path.name == name:
                return path
        for path in files:
            if path.name.lower() == name.lower():
                return path
        raise DocumentError(404, "document_not_found", f"No document called {name!r} in data/")

    def info(self, path: Path) -> dict:
        parsed = self.parser.cached(path)
        pages = {"full": 0, "degraded": 0, "deferred": 0}
        parsers: dict[str, int] = {}
        for page in parsed.pages if parsed else []:
            pages[page.quality] += 1
            if page.text.strip():
                parsers[page.parser] = parsers.get(page.parser, 0) + 1
        entry = self.corpus.entries().get(path.name, {}) if self.corpus else {}
        return {
            "name": path.name,
            "size": path.stat().st_size,
            "parsed": parsed is not None,
            "pages": pages,
            "parsers": parsers,
            "description": entry.get("description", ""),
            "user_description": entry.get("user_description"),
            "description_matches": entry.get("fits"),
            "description_note": entry.get("note", ""),
        }

    # ---- writes ------------------------------------------------------------

    def save(self, filename: str, content: bytes, description: str | None = None) -> dict:
        name = safe_name(filename)
        if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            allowed = ", ".join(sorted(SUPPORTED_SUFFIXES))
            raise DocumentError(415, "unsupported_type", f"{name}: supported types are {allowed}")
        if len(content) > self.max_bytes:
            limit = self.max_bytes // (1024 * 1024)
            raise DocumentError(413, "too_large", f"{name} is larger than the {limit} MB limit")
        target = (self.data_dir / name).resolve()
        if target.parent != self.data_dir.resolve():  # belt and braces after safe_name
            raise DocumentError(400, "bad_filename", f"Not a usable file name: {filename!r}")

        self.data_dir.mkdir(parents=True, exist_ok=True)
        temp = self.data_dir / f".upload-{uuid.uuid4().hex}.tmp"  # unsupported suffix: never synced
        temp.write_bytes(content)
        os.replace(temp, target)
        if description is not None and self.corpus is not None:
            self.corpus.set_user_description(name, description)
        return self._synced(target)

    def set_description(self, name: str, description: str | None) -> dict:
        path = self.resolve(name)
        if self.corpus is None:
            raise DocumentError(503, "descriptions_unavailable", "Corpus descriptions are not enabled")
        self.corpus.set_user_description(path.name, description)
        return self._synced(path)

    def delete(self, name: str) -> None:
        self.resolve(name).unlink()
        self.sync(True)  # removes its chunks and its corpus entry

    # ---- internals -----------------------------------------------------------

    def _files(self) -> list[Path]:
        if not self.data_dir.exists():
            return []
        return sorted(
            path
            for path in self.data_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        )

    def _synced(self, path: Path) -> dict:
        stats = self.sync(True) or {}
        warnings = [w for w in stats.get("warnings", []) if w.startswith(f"{path.name}:")]
        return self.info(path) | {"warnings": warnings}
