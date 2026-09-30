"""Incremental ingestion + auto-sync — fully offline.

Real Qdrant (in-memory), real loaders and splitter; only the embedding model
is a deterministic fake that counts how many chunks it was asked to embed.
"""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from qdrant_client import QdrantClient

from app.config import settings
from app.graph.build import build_graph
from app.graph.nodes.reflect import Reflection
from app.graph.nodes.contextualize_question import Contextualized
from app.rag.ingest import AutoSync, EmbeddingModelMismatchError, ingest
from app.rag.retriever import get_retriever


class CountingEmbeddings(Embeddings):
    def __init__(self, size: int = 16):
        self._inner = DeterministicFakeEmbedding(size=size)
        self.embedded = 0  # chunks embedded (probe queries not counted)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded += len(texts)
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)


def paragraphs(n: int, marker: str = "v1") -> str:
    """n paragraphs of ~670 chars each -> one chunk per paragraph."""
    return "\n\n".join(f"Paragraph {i} {marker}: " + f"word{i} " * 110 for i in range(n))


@pytest.fixture
def client():
    client = QdrantClient(":memory:")
    yield client
    client.close()


@pytest.fixture
def data_dir(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "handbook.md").write_text(paragraphs(6), encoding="utf-8")
    (folder / "faq.md").write_text("Parking is free on weekends.", encoding="utf-8")
    return folder


@pytest.fixture
def embeddings():
    return CountingEmbeddings()


def run(data_dir, client, embeddings, **kwargs):
    embeddings.embedded = 0
    return ingest(data_dir, client=client, embeddings=embeddings, **kwargs)


def stored_texts(client) -> list[str]:
    points, _ = client.scroll(settings.qdrant_collection, limit=1000, with_payload=True)
    return [point.payload["page_content"] for point in points]


def test_first_sync_embeds_every_chunk(data_dir, client, embeddings):
    stats = run(data_dir, client, embeddings)

    assert stats == {"files": 2, "chunks": 7, "added": 7, "removed": 0}
    assert embeddings.embedded == 7
    assert len(stored_texts(client)) == 7


def test_rerun_without_changes_embeds_nothing_and_adds_no_duplicates(data_dir, client, embeddings):
    run(data_dir, client, embeddings)
    stats = run(data_dir, client, embeddings)

    assert embeddings.embedded == 0
    assert stats["added"] == stats["removed"] == 0
    assert len(stored_texts(client)) == 7


def test_editing_one_paragraph_reembeds_only_that_chunk(data_dir, client, embeddings):
    run(data_dir, client, embeddings)
    text = (data_dir / "handbook.md").read_text(encoding="utf-8")
    edited = text.replace("Paragraph 4 v1", "Paragraph 4 v2")
    (data_dir / "handbook.md").write_text(edited, encoding="utf-8")

    stats = run(data_dir, client, embeddings)

    assert embeddings.embedded == 1
    assert stats["added"] == stats["removed"] == 1
    texts = stored_texts(client)
    assert len(texts) == 7
    assert any("Paragraph 4 v2" in t for t in texts)
    assert not any("Paragraph 4 v1" in t for t in texts)  # stale version gone


def test_new_file_embeds_only_that_file(data_dir, client, embeddings):
    run(data_dir, client, embeddings)
    (data_dir / "benefits.md").write_text(paragraphs(3, "benefits"), encoding="utf-8")

    stats = run(data_dir, client, embeddings)

    assert embeddings.embedded == 3
    assert stats == {"files": 3, "chunks": 10, "added": 3, "removed": 0}


def test_deleted_file_is_removed_without_embedding(data_dir, client, embeddings):
    run(data_dir, client, embeddings)
    (data_dir / "faq.md").unlink()

    stats = run(data_dir, client, embeddings)

    assert embeddings.embedded == 0
    assert stats["removed"] == 1
    assert not any("Parking" in t for t in stored_texts(client))


def test_reset_rebuilds_from_scratch(data_dir, client, embeddings):
    run(data_dir, client, embeddings)
    stats = run(data_dir, client, embeddings, reset=True)

    assert embeddings.embedded == 7
    assert stats == {"files": 2, "chunks": 7, "added": 7, "removed": 0}
    assert len(stored_texts(client)) == 7


def test_missing_data_dir_raises_and_keeps_existing_chunks(data_dir, client, embeddings):
    run(data_dir, client, embeddings)

    with pytest.raises(FileNotFoundError):
        run(data_dir / "typo", client, embeddings)
    assert len(stored_texts(client)) == 7


def test_new_model_with_different_vector_size_fails_clearly_and_keeps_data(
    data_dir, client, embeddings, monkeypatch
):
    run(data_dir, client, embeddings)
    monkeypatch.setattr(settings, "embedding_model", "some-bigger-model")

    with pytest.raises(EmbeddingModelMismatchError, match="--reset"):
        run(data_dir, client, CountingEmbeddings(size=32))
    assert len(stored_texts(client)) == 7  # nothing deleted before the error


def test_auto_sync_runs_only_when_the_folder_changes(data_dir, client, embeddings):
    sync = AutoSync(client, data_dir, embeddings)

    assert sync()["added"] == 7
    assert sync() is None  # unchanged -> no work at all
    (data_dir / "faq.md").unlink()
    assert sync()["removed"] == 1


def test_file_deleted_during_chat_disappears_from_answers(data_dir, client, embeddings):
    """chat.py's flow: one shared client for sync + retrieval, sync before
    each question. k=4 covers every chunk's file here, so faq.md is
    retrieved whenever it exists."""
    (data_dir / "handbook.md").write_text("Vacation is 20 days per year.", encoding="utf-8")
    sync = AutoSync(client, data_dir, embeddings)
    sync()
    model = GenericFakeChatModel(
        messages=iter([AIMessage(content="answer [1]"), AIMessage(content="answer [1]")])
    )
    graph = build_graph(
        model=model,
        grader_model=GenericFakeChatModel(messages=iter([])),  # never called: no rewrites
        retriever=get_retriever(client, embeddings),
        grader=lambda question, query, doc: True,
        contextualizer=lambda question, history: Contextualized(is_clear=True, question=question),
        critic=lambda question, documents, answer: Reflection(critique="", grounded=True),
    )

    def sources_for(question: str) -> set[str]:
        sync()
        result = graph.invoke({"messages": [HumanMessage(content=question)]})
        return {doc.metadata["source"] for doc in result["documents"]}

    assert sources_for("Where can I park?") == {"faq.md", "handbook.md"}
    (data_dir / "faq.md").unlink()
    assert sources_for("Where can I park?") == {"handbook.md"}
