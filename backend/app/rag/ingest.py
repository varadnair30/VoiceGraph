"""Document ingestion: data/ -> load -> chunk -> embed -> Qdrant, incrementally.

Supported: .pdf, .md, .txt. Chunking uses recursive character splitting
(splits on paragraph -> sentence -> word boundaries, in that order), which
keeps semantic units together better than fixed-size slicing.

Incremental sync — the collection MIRRORS the data folder:
  - Every chunk gets a content-derived ID (source + page + text + embedding
    model). Same text => same ID, so Qdrant itself records what's stored.
  - Each run: chunk everything (local, free), diff the IDs against the
    collection, embed ONLY the new ones, then delete the stale ones (edited
    text, removed files). Re-running with no changes makes zero embedding calls.
  - New chunks are added before stale ones are deleted, so a concurrent
    reader never sees a gap.
"""

import uuid
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from app.config import settings
from app.rag.retriever import get_embeddings, get_qdrant_client

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}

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


def load_documents(data_dir: str | Path) -> list[Document]:
    docs: list[Document] = []
    for path in _supported_files(data_dir):
        if path.suffix.lower() == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
        else:
            docs.extend(TextLoader(str(path), encoding="utf-8").load())

    # Normalize source metadata to a short, citable form
    for doc in docs:
        doc.metadata["source"] = Path(doc.metadata.get("source", "unknown")).name
    return docs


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
    reset: bool = False,
) -> dict:
    """Sync the collection to mirror `data_dir`. Returns stats for the CLI.

    reset=True deletes the collection first and re-embeds everything.
    """
    client = client or get_qdrant_client()
    embeddings = embeddings or get_embeddings()
    collection = settings.qdrant_collection

    # Load BEFORE touching the store: a missing data dir raises here instead
    # of being mistaken for "all files deleted".
    docs = load_documents(data_dir or settings.data_dir)

    if reset and client.collection_exists(collection):
        client.delete_collection(collection)

    wanted = {chunk_id(chunk): chunk for chunk in chunk_documents(docs)}
    stored = _stored_ids(client) if client.collection_exists(collection) else set()
    to_add = [point_id for point_id in wanted if point_id not in stored]
    to_remove = list(stored - wanted.keys())

    if to_add:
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

    return {
        "files": len({d.metadata["source"] for d in docs}),
        "chunks": len(wanted),
        "added": len(to_add),
        "removed": len(to_remove),
    }


def summarize(stats: dict) -> str:
    return (
        f"{stats['files']} file(s), {stats['chunks']} chunks — "
        f"{stats['added']} embedded, {stats['chunks'] - stats['added']} reused, "
        f"{stats['removed']} removed"
    )


def data_fingerprint(data_dir: str | Path) -> tuple:
    """Cheap change detector for the data folder: path, size and mtime of
    every supported file. No file contents are read."""
    fingerprint = []
    for path in _supported_files(data_dir):
        stat = path.stat()
        fingerprint.append((str(path), stat.st_size, stat.st_mtime_ns))
    return tuple(fingerprint)


class AutoSync:
    """Re-runs `ingest` only when the data folder has changed since last time.

    Meant for long-running processes (chat.py now, the API server later) that
    hold the Qdrant client: syncing through the SAME client means deletions
    take effect immediately, including in embedded mode's in-memory copy.
    """

    def __init__(
        self,
        client: QdrantClient,
        data_dir: str | Path | None = None,
        embeddings: Embeddings | None = None,
    ):
        self.client = client
        self.data_dir = data_dir or settings.data_dir
        self.embeddings = embeddings
        self._fingerprint: tuple | None = None

    def __call__(self) -> dict | None:
        """Returns ingest stats if a sync ran, None if nothing changed."""
        fingerprint = data_fingerprint(self.data_dir)
        if fingerprint == self._fingerprint:
            return None
        stats = ingest(self.data_dir, client=self.client, embeddings=self.embeddings)
        # Recorded only after success; taken BEFORE the sync, so a file that
        # changes mid-sync is picked up next time.
        self._fingerprint = fingerprint
        return stats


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
