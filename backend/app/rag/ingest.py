"""Document ingestion: data/ -> parse -> chunk -> embed -> Qdrant, incrementally.

Supported: .pdf, .docx, .pptx, .doc, .csv, .md, .txt — parsed by the chain in
app/rag/parsers (Unstructured API -> local fallback -> deferred, with a page
cache). Chunking uses recursive character splitting (paragraph -> sentence
-> word boundaries), which keeps semantic units together better than
fixed-size slicing.

Incremental sync — the collection MIRRORS the data folder:
  - Every chunk gets a content-derived ID (source + page + text + embedding
    model). Same text => same ID, so Qdrant itself records what's stored.
  - Each run: chunk everything (local, free), diff the IDs against the
    collection, embed ONLY the new ones, then delete the stale ones (edited
    text, removed files). Re-running with no changes makes zero embedding calls.
  - New chunks are added before stale ones are deleted, so a concurrent
    reader never sees a gap.
"""

import time
import uuid
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from app.config import settings
from app.rag.corpus import CorpusStore, default_corpus_store
from app.rag.parsers import SUPPORTED_SUFFIXES, DocumentParser, ParsedFile, default_document_parser
from app.rag.retriever import get_embeddings, get_qdrant_client

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Fixed namespace so the same chunk always hashes to the same UUID.
_CHUNK_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "voicegraph/chunks")


class EmbeddingModelMismatchError(RuntimeError):
    """The collection's vector size doesn't match the current embedding model."""


def _supported_files(data_dir: str | Path) -> list[Path]:
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path.resolve()}")
    return [
        path
        for path in sorted(data_path.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    ]


def document_names(data_dir: str | Path | None = None) -> list[str]:
    """The supported files currently in data/ (names only) — what "this
    document" can refer to. Empty if the folder doesn't exist."""
    try:
        return [path.name for path in _supported_files(data_dir or settings.data_dir)]
    except FileNotFoundError:
        return []


def parse_files(data_dir: str | Path, parser: DocumentParser) -> list[ParsedFile]:
    return [parser.parse(path) for path in _supported_files(data_dir)]


def to_documents(parsed: list[ParsedFile]) -> list[Document]:
    """One Document per page that has text. `source` is the file name (what
    gets cited); `page` is 1-based (PDF page, slide, CSV row group)."""
    return [
        Document(
            page_content=page.text,
            metadata={"source": file.source, "page": page.page, "parser": page.parser},
        )
        for file in parsed
        for page in file.pages
        if page.text.strip()
    ]


def load_documents(data_dir: str | Path, parser: DocumentParser | None = None) -> list[Document]:
    return to_documents(parse_files(data_dir, parser or default_document_parser()))


def parse_report(parsed: list[ParsedFile]) -> dict:
    pages = {"full": 0, "degraded": 0, "deferred": 0}
    parsers: dict[str, int] = {}
    for file in parsed:
        for page in file.pages:
            pages[page.quality] += 1
            if page.text.strip():
                parsers[page.parser] = parsers.get(page.parser, 0) + 1
    return {
        "pages": pages,
        "parsers": parsers,
        "warnings": [warning for file in parsed for warning in file.warnings],
    }


def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


def chunk_id(chunk: Document) -> str:
    """Content fingerprint. The embedding model is part of it, so switching
    models re-embeds everything instead of mixing incompatible vectors."""
    key = "\x1f".join(
        [
            settings.embedding_model,
            chunk.metadata.get("source", ""),
            str(chunk.metadata.get("page", "")),
            chunk.page_content,
        ]
    )
    return str(uuid.uuid5(_CHUNK_ID_NAMESPACE, key))


def ingest(
    data_dir: str | Path | None = None,
    *,
    client: QdrantClient | None = None,
    embeddings: Embeddings | None = None,
    parser: DocumentParser | None = None,
    corpus: CorpusStore | None = None,
    reset: bool = False,
    progress=None,
) -> dict:
    """Sync the collection to mirror `data_dir`. Returns stats for the CLI.

    reset=True deletes the collection first and re-embeds everything.
    corpus: when given, each new/changed document's description is
    (re)generated and the corpus description re-assembled (app/rag/corpus.py).
    progress: called with {"stage": "embedding" | "done", ...} (app/api/progress.py).
    """
    progress = progress or (lambda event: None)
    client = client or get_qdrant_client()
    embeddings = embeddings or get_embeddings()
    collection = settings.qdrant_collection

    # Load BEFORE touching the store: a missing data dir raises here instead
    # of being mistaken for "all files deleted".
    parsed = parse_files(data_dir or settings.data_dir, parser or default_document_parser())
    docs = to_documents(parsed)

    if reset and client.collection_exists(collection):
        drop_collection(client, collection)

    wanted = {chunk_id(chunk): chunk for chunk in chunk_documents(docs)}
    stored = _stored_ids(client) if client.collection_exists(collection) else set()
    to_add = [point_id for point_id in wanted if point_id not in stored]
    to_remove = list(stored - wanted.keys())

    if to_add:
        progress({"stage": "embedding", "chunks": len(to_add)})
        _ensure_collection(client, embeddings)
        store = QdrantVectorStore(
            client=client,
            collection_name=collection,
            embedding=embeddings,
            validate_collection_config=False,  # _ensure_collection just did it
        )
        store.add_documents([wanted[point_id] for point_id in to_add], ids=to_add)
    if to_remove:
        client.delete(collection, points_selector=models.PointIdsList(points=to_remove))
    if not client.collection_exists(collection):
        # Even with NO documents the collection must exist: chat.py and the
        # API open a retriever on it at startup. Starting empty and uploading
        # via POST /documents is a normal flow — it used to crash here.
        _ensure_collection(client, embeddings)

    report = parse_report(parsed)
    if corpus is not None:
        report["warnings"] += corpus.refresh(parsed)
    progress({"stage": "done", "added": len(to_add), "removed": len(to_remove)})
    return {
        "files": len(parsed),
        "chunks": len(wanted),
        "added": len(to_add),
        "removed": len(to_remove),
        **report,
    }


def summarize(stats: dict) -> str:
    text = (
        f"{stats['files']} file(s), {stats['chunks']} chunks — "
        f"{stats['added']} embedded, {stats['chunks'] - stats['added']} reused, "
        f"{stats['removed']} removed"
    )
    pages = stats.get("pages")
    if pages and (pages["degraded"] or pages["deferred"] or stats.get("parsers")):
        parsers = ", ".join(f"{count} {name}" for name, count in sorted(stats["parsers"].items()))
        text += (
            f" | pages: {pages['full']} full, {pages['degraded']} degraded, "
            f"{pages['deferred']} deferred ({parsers or 'no text'})"
        )
    return text


def sync_report(stats: dict) -> list[str]:
    """The summary line plus one line per parser warning — so a page that
    fell back or was deferred is always visible, never silent."""
    return [summarize(stats), *(f"warning: {w}" for w in stats.get("warnings", []))]


def pending_pages(stats: dict | None) -> int:
    """Pages a later sync may still improve (degraded or deferred)."""
    if not stats or "pages" not in stats:
        return 0
    return stats["pages"]["degraded"] + stats["pages"]["deferred"]


def data_fingerprint(data_dir: str | Path) -> tuple:
    """Cheap change detector for the data folder: path, size and mtime of
    every supported file. No file contents are read."""
    fingerprint = []
    for path in _supported_files(data_dir):
        stat = path.stat()
        fingerprint.append((str(path), stat.st_size, stat.st_mtime_ns))
    return tuple(fingerprint)


_DEFAULT = object()


class AutoSync:
    """Re-runs `ingest` when the data folder has changed since last time — or
    when the last sync left pages a retry might improve (degraded/deferred,
    e.g. the cloud parser was rate-limited) and the retry interval has passed.

    Meant for long-running processes (chat.py, the API server) that hold the
    Qdrant client: syncing through the SAME client means deletions take
    effect immediately, including in embedded mode's in-memory copy. It also
    holds ONE parser, so OCR models and the API client load once.
    """

    def __init__(
        self,
        client: QdrantClient,
        data_dir: str | Path | None = None,
        embeddings: Embeddings | None = None,
        parser: DocumentParser | None = None,
        retry_interval_s: float | None = None,
        clock=time.monotonic,
        corpus: CorpusStore | None | object = _DEFAULT,
    ):
        self.client = client
        self.data_dir = data_dir or settings.data_dir
        self.embeddings = embeddings
        self.parser = parser or default_document_parser()
        # The real corpus store by default; tests pass corpus=None (no LLM calls).
        self.corpus = default_corpus_store() if corpus is _DEFAULT else corpus
        self.retry_interval_s = (
            settings.parse_retry_minutes * 60 if retry_interval_s is None else retry_interval_s
        )
        self.clock = clock
        self.progress = None  # see ingest(progress=...)
        self._fingerprint: tuple | None = None
        self._pending = 0
        self._last_sync = 0.0

    def __call__(self, force: bool = False) -> dict | None:
        """Returns ingest stats if a sync ran, None if nothing changed.
        force=True syncs regardless — e.g. after a user's description changed,
        which alters no file but needs the corpus re-reconciled."""
        fingerprint = data_fingerprint(self.data_dir)
        retry_due = self._pending and self.clock() - self._last_sync >= self.retry_interval_s
        if not force and fingerprint == self._fingerprint and not retry_due:
            return None
        stats = ingest(
            self.data_dir,
            client=self.client,
            embeddings=self.embeddings,
            parser=self.parser,
            corpus=self.corpus,
            progress=self.progress,
        )
        # Recorded only after success; taken BEFORE the sync, so a file that
        # changes mid-sync is picked up next time.
        self._fingerprint = fingerprint
        self._pending = pending_pages(stats)
        self._last_sync = self.clock()
        return stats


def drop_collection(client: QdrantClient, collection: str) -> None:
    """Delete a collection AND its points.

    Points are purged first because qdrant-client's embedded mode on Windows
    (verified with 1.19.1) leaves a deleted collection's storage on disk and
    RE-LOADS it when a collection of the same name is created again. A plain
    delete_collection made `--reset` resurrect every old chunk — including
    text since edited or deleted, which then never got removed. Purging the
    points first makes whatever is left behind empty. Harmless in server mode.
    """
    client.delete(collection, points_selector=models.FilterSelector(filter=models.Filter()))
    client.delete_collection(collection)


def stored_texts(client: QdrantClient, limit: int = 5000) -> list[str]:
    """The text of (up to `limit`) stored chunks — for voice keyterms."""
    texts: list[str] = []
    offset = None
    while len(texts) < limit:
        points, offset = client.scroll(
            settings.qdrant_collection,
            limit=min(1000, limit - len(texts)),
            offset=offset,
            with_payload=["page_content"],
            with_vectors=False,
        )
        texts += [str((point.payload or {}).get("page_content", "")) for point in points]
        if offset is None:
            break
    return texts


def _stored_ids(client: QdrantClient) -> set[str]:
    ids: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            settings.qdrant_collection,
            limit=1000,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        ids.update(str(point.id) for point in points)
        if offset is None:
            return ids


def _ensure_collection(client: QdrantClient, embeddings: Embeddings) -> None:
    """Create the collection if missing, sizing vectors from a probe
    embedding; refuse to mix vector sizes in an existing one."""
    vector_size = len(embeddings.embed_query("probe"))
    if not client.collection_exists(settings.qdrant_collection):
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=models.VectorParams(
                size=vector_size, distance=models.Distance.COSINE
            ),
        )
        return

    stored_size = client.get_collection(settings.qdrant_collection).config.params.vectors.size
    if stored_size != vector_size:
        raise EmbeddingModelMismatchError(
            f"Collection '{settings.qdrant_collection}' holds {stored_size}-dim "
            f"vectors, but EMBEDDING_MODEL '{settings.embedding_model}' produces "
            f"{vector_size}-dim ones. Re-embed everything with "
            "`uv run python backend/scripts/ingest.py --reset`."
        )
