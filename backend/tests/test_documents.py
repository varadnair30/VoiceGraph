"""Stage 5b tests — document management over HTTP, offline.

A REAL pipeline behind the endpoints: the DocumentService syncs through
AutoSync into an in-memory Qdrant, with real local parsers, a fake embedder
and a fake describer — so an upload is really parsed, chunked, embedded and
described, and a delete really removes chunks and the description.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from fpdf import FPDF
from langchain_core.embeddings import DeterministicFakeEmbedding
from qdrant_client import QdrantClient

from app.api.server import AppRuntime, create_app
from app.config import settings
from app.rag.corpus import CorpusStore, DocumentDescription
from app.rag.documents import DocumentService, parse_about_command, safe_name
from app.rag.ingest import AutoSync
from app.rag.parsers import DocumentParser

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def pdf_bytes(text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


class FakeDescriber:
    def __init__(self):
        self.calls = []

    def __call__(self, name, sample, user_description):
        self.calls.append((name, user_description))
        topics = sample.split(".")[0]
        fits = None if not user_description else ("HR" not in user_description or "HR" in sample)
        description = f"{user_description}: {topics}" if fits else topics
        note = f"looks like: {topics}" if fits is False else ""
        return DocumentDescription(
            content_topics=topics, user_description_fits=fits, note=note, description=description
        )


@asynccontextmanager
async def running(tmp_path, max_bytes=25 * 1024 * 1024):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    client = QdrantClient(":memory:")
    describer = FakeDescriber()
    corpus = CorpusStore(tmp_path / "corpus.json", describer, override="")
    auto_sync = AutoSync(
        client, data_dir, DeterministicFakeEmbedding(size=16),
        parser=DocumentParser(cache_dir=tmp_path / "cache"), corpus=corpus,
    )
    service = DocumentService(
        data_dir, sync=lambda force: auto_sync(force=force), parser=auto_sync.parser,
        corpus=corpus, max_bytes=max_bytes,
    )
    app = create_app(lambda checkpointer: AppRuntime(SimpleNamespace(), documents=service), tmp_path / "db")
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            yield SimpleNamespace(http=http, data_dir=data_dir, qdrant=client, describer=describer)
    client.close()


def stored_sources(qdrant) -> set[str]:
    if not qdrant.collection_exists(settings.qdrant_collection):
        return set()
    points, _ = qdrant.scroll(settings.qdrant_collection, limit=1000, with_payload=True)
    return {p.payload["metadata"]["source"] for p in points}


async def upload(http, name, content, description=None):
    data = {"description": description} if description is not None else None
    return await http.post("/documents", files={"file": (name, content)}, data=data)


async def test_upload_parses_embeds_and_describes(tmp_path):
    async with running(tmp_path) as env:
        response = await upload(env.http, "policy.pdf", pdf_bytes("Refund policy for customers."), "Rules for India")

        assert response.status_code == 200
        doc = response.json()
        assert doc["name"] == "policy.pdf" and doc["parsed"] is True
        assert doc["pages"] == {"full": 1, "degraded": 0, "deferred": 0}
        assert doc["parsers"] == {"pdfplumber": 1}
        assert doc["description"] == "Rules for India: Refund policy for customers"
        assert doc["user_description"] == "Rules for India" and doc["description_matches"] is True
        assert (env.data_dir / "policy.pdf").exists()
        assert stored_sources(env.qdrant) == {"policy.pdf"}


async def test_a_mismatching_description_comes_back_as_a_warning(tmp_path):
    async with running(tmp_path) as env:
        doc = (await upload(env.http, "q3.pdf", pdf_bytes("Q3 regional sales targets."), "Company HR policy")).json()

    assert doc["description_matches"] is False
    assert doc["description"] == "Q3 regional sales targets"
    assert "doesn't match its content" in doc["warnings"][0]


async def test_list_shows_every_document_with_its_status(tmp_path):
    async with running(tmp_path) as env:
        await upload(env.http, "a.pdf", pdf_bytes("Alpha document."))
        await upload(env.http, "b.csv", b"name,city\nAsha,Pune\n")
        listing = (await env.http.get("/documents")).json()["documents"]

    assert [d["name"] for d in listing] == ["a.pdf", "b.csv"]
    assert listing[1]["parsers"] == {"csv": 1}
    assert all(d["description"] for d in listing)


async def test_changing_a_description_re_reconciles_without_re_uploading(tmp_path):
    async with running(tmp_path) as env:
        await upload(env.http, "a.pdf", pdf_bytes("Alpha document."))
        response = await env.http.put("/documents/a.pdf/description", json={"description": "Team notes"})
        missing = await env.http.put("/documents/nope.pdf/description", json={"description": "x"})

    assert response.json()["description"] == "Team notes: Alpha document"
    assert env.describer.calls == [("a.pdf", None), ("a.pdf", "Team notes")]
    assert missing.status_code == 404 and missing.json()["detail"]["code"] == "document_not_found"


async def test_delete_removes_the_file_its_chunks_and_its_description(tmp_path):
    async with running(tmp_path) as env:
        await upload(env.http, "a.pdf", pdf_bytes("Alpha document."))
        await upload(env.http, "b.pdf", pdf_bytes("Beta document."))
        response = await env.http.delete("/documents/a.pdf")
        listing = (await env.http.get("/documents")).json()["documents"]
        missing = await env.http.delete("/documents/a.pdf")
        sources = stored_sources(env.qdrant)

    assert response.json() == {"deleted": "a.pdf"}
    assert not (env.data_dir / "a.pdf").exists()
    assert sources == {"b.pdf"}
    assert [d["name"] for d in listing] == ["b.pdf"]
    assert missing.status_code == 404


async def test_reupload_replaces_and_keeps_the_users_description(tmp_path):
    async with running(tmp_path) as env:
        await upload(env.http, "a.pdf", pdf_bytes("Version one."), "Team notes")
        doc = (await upload(env.http, "a.pdf", pdf_bytes("Version two."))).json()

    assert doc["description"] == "Team notes: Version two"
    assert len(list(env.data_dir.iterdir())) == 1


async def test_unsupported_types_and_oversized_files_are_refused(tmp_path):
    async with running(tmp_path, max_bytes=1000) as env:
        exe = await upload(env.http, "tool.exe", b"MZ...")
        big = await upload(env.http, "big.pdf", b"x" * 1001)

    assert exe.status_code == 415 and exe.json()["detail"]["code"] == "unsupported_type"
    assert big.status_code == 413 and big.json()["detail"]["code"] == "too_large"
    assert list(env.data_dir.iterdir()) == []  # nothing was written


async def test_a_path_in_the_file_name_can_never_escape_data(tmp_path):
    async with running(tmp_path) as env:
        response = await upload(env.http, "../../evil.pdf", pdf_bytes("Sneaky document."))

    assert response.status_code == 200 and response.json()["name"] == "evil.pdf"
    assert (env.data_dir / "evil.pdf").exists()
    assert not (tmp_path / "evil.pdf").exists() and not (tmp_path.parent / "evil.pdf").exists()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../evil.pdf", "evil.pdf"),
        ("C:\\Windows\\system32\\evil.pdf", "evil.pdf"),
        ("My offer (final).pdf", "My offer (final).pdf"),
        ("weird<>|name.pdf", "weird_name.pdf"),
        (".hidden.pdf", "hidden.pdf"),  # leading dots stripped, not refused
    ],
)
def test_safe_names(raw, expected):
    assert safe_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "..", "...", "///"])
def test_unusable_names_are_rejected(raw):
    with pytest.raises(Exception, match="usable file name"):
        safe_name(raw)


@pytest.mark.parametrize(
    ("rest", "expected"),
    [
        ('"my offer letter.pdf" HR letter for India', ("my offer letter.pdf", "HR letter for India")),
        ("policy.pdf Company rules", ("policy.pdf", "Company rules")),
        ("policy.pdf", ("policy.pdf", None)),
        ("'q3 deck.pptx'", ("q3 deck.pptx", None)),
    ],
)
def test_about_command_parsing(rest, expected):
    assert parse_about_command(rest) == expected
