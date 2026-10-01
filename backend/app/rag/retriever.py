"""Qdrant-backed retriever — the graph's read path into the vector store.

Client selection is controlled by settings.qdrant_mode:
  - "server": the Qdrant server at settings.qdrant_url (docker compose).
    Fails loudly if unreachable — no silent switch to a different store.
  - "local":  Qdrant's EMBEDDED mode — same client API, data persisted under
    settings.qdrant_local_path, zero Docker. The folder is locked by one
    process at a time (e.g. quit chat.py before running ingest.py).
  - "auto":   try the server, fall back to local mode with a warning
    (infrastructure fallback, by detection). Note the two stores hold
    SEPARATE data — ingest and chat must land on the same one.
"""

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from app.config import settings


class QdrantConnectionError(RuntimeError):
    """Qdrant could not be opened; the message says what to do about it."""


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=settings.embedding_model)


def _server_client() -> QdrantClient:
    client = QdrantClient(url=settings.qdrant_url, timeout=3)
    client.get_collections()  # ping — raises if the server is down
    print(f"[rag] Qdrant server mode ({settings.qdrant_url})")
    return client


def _local_client() -> QdrantClient:
    try:
        client = QdrantClient(path=settings.qdrant_local_path)
    except RuntimeError as exc:
        if "already accessed" not in str(exc):
            raise
        raise QdrantConnectionError(
            f"Local Qdrant storage '{settings.qdrant_local_path}' is in use by "
            "another process (embedded mode allows only one at a time). Close "
            "the other script (e.g. chat.py), or start the server with "
            "`docker compose up -d` and set QDRANT_MODE=server."
        ) from exc
    print(f"[rag] Qdrant embedded local mode ({settings.qdrant_local_path})")
    return client


def get_qdrant_client() -> QdrantClient:
    if settings.qdrant_mode == "local":
        return _local_client()

    try:
        return _server_client()
    except Exception as exc:
        if settings.qdrant_mode == "server":
            raise QdrantConnectionError(
                f"Qdrant server unreachable at {settings.qdrant_url} "
                "(QDRANT_MODE=server). Start it with `docker compose up -d`."
            ) from exc

    print(
        f"[rag] WARNING: Qdrant server unreachable at {settings.qdrant_url} — "
        "falling back to embedded local mode. Local data is separate from the "
        "server's; set QDRANT_MODE to 'server' or 'local' to pin one."
    )
    return _local_client()


def get_vector_store(
    client: QdrantClient | None = None, embeddings: Embeddings | None = None
) -> QdrantVectorStore:
    return QdrantVectorStore(
        client=client or get_qdrant_client(),
        collection_name=settings.qdrant_collection,
        embedding=embeddings or get_embeddings(),
    )


def get_retriever(
    client: QdrantClient | None = None, embeddings: Embeddings | None = None
):
    """Vector-store retriever (similarity search, top-k).

    Pass the client you sync through (see ingest.AutoSync) so reads and
    writes share one connection — required in embedded mode, where the
    storage folder is locked to a single client.
    """
    return get_vector_store(client, embeddings).as_retriever(
        search_kwargs={"k": settings.retrieval_k}
    )


class LockedRetriever:
    """A retriever that shares one lock with ingestion, for multi-threaded use.

    The API server answers several threads at once (each graph run's nodes
    execute on worker threads), while AutoSync may be writing to the same
    Qdrant client. Embedded (local) mode is an in-process data structure, not
    a server, so a search during an upsert/delete is unsafe. Every Qdrant
    access therefore takes `lock`. The query EMBEDDING — an OpenAI network
    call — happens outside it, so concurrent requests only serialize on the
    millisecond-scale local search. Server mode doesn't need this, but the
    lock costs nothing there.
    """

    def __init__(self, store: QdrantVectorStore, lock, k: int | None = None):
        self.store = store
        self.lock = lock
        self.k = k or settings.retrieval_k

    def invoke(self, query: str):
        vector = self.store.embeddings.embed_query(query)
        with self.lock:
            return self.store.similarity_search_by_vector(vector, k=self.k)
