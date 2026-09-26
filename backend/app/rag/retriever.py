"""Qdrant-backed retriever — the graph's read path into the vector store.

Client selection (infrastructure fallback, by detection):
  1. Try the Qdrant server at settings.qdrant_url (docker compose).
  2. If unreachable, fall back to Qdrant's EMBEDDED local mode — same
     client API, data persisted under settings.qdrant_local_path, zero
     Docker required. Dev-only convenience; Stage 8 pins the server.
"""

from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from app.config import settings


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=settings.embedding_model)


def get_qdrant_client() -> QdrantClient:
    try:
        client = QdrantClient(url=settings.qdrant_url, timeout=3)
        client.get_collections()  # ping — raises if the server is down
        print(f"[rag] Qdrant server mode ({settings.qdrant_url})")
        return client
    except Exception:
        print(f"[rag] Qdrant server unreachable — embedded local mode ({settings.qdrant_local_path})")
        return QdrantClient(path=settings.qdrant_local_path)


def get_vector_store(client: QdrantClient | None = None) -> QdrantVectorStore:
    return QdrantVectorStore(
        client=client or get_qdrant_client(),
        collection_name=settings.qdrant_collection,
        embedding=get_embeddings(),
    )


def get_retriever():
    """Vector-store retriever (similarity search, top-k)."""
    return get_vector_store().as_retriever(
        search_kwargs={"k": settings.retrieval_k}
    )
