"""Document ingestion: data/ -> load -> chunk -> embed -> Qdrant.

Supported: .pdf, .md, .txt. Chunking uses recursive character splitting
(splits on paragraph -> sentence -> word boundaries, in that order), which
keeps semantic units together better than fixed-size slicing.
"""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from app.config import settings
from app.rag.retriever import get_embeddings, get_qdrant_client, get_vector_store

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def load_documents(data_dir: str | Path) -> list[Document]:
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path.resolve()}")

    docs: list[Document] = []
    for path in sorted(data_path.rglob("*")):
        if path.suffix.lower() == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
        elif path.suffix.lower() in {".md", ".txt"}:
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


def ingest(data_dir: str | Path | None = None) -> dict:
    """Full ingestion run. Returns stats for the CLI to print."""
    docs = load_documents(data_dir or settings.data_dir)
    if not docs:
        return {"files": 0, "chunks": 0}

    chunks = chunk_documents(docs)

    client = get_qdrant_client()
    _ensure_collection(client)
    get_vector_store(client).add_documents(chunks)
    return {"files": len({d.metadata["source"] for d in docs}), "chunks": len(chunks)}


def _ensure_collection(client: QdrantClient) -> None:
    """Create the collection if missing, sizing vectors from a probe
    embedding so this stays correct if the embedding model changes."""
    if client.collection_exists(settings.qdrant_collection):
        return
    vector_size = len(get_embeddings().embed_query("probe"))
    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=models.VectorParams(
            size=vector_size, distance=models.Distance.COSINE
        ),
    )
