"""Qdrant client selection (QDRANT_MODE) — offline.

Local mode uses a real embedded Qdrant in a temp dir; "unreachable server"
is a closed localhost port. No Docker, no OpenAI.
"""

import pytest

from app.config import settings
from app.rag.retriever import QdrantConnectionError, get_qdrant_client

UNREACHABLE_URL = "http://127.0.0.1:1"


@pytest.fixture
def qdrant_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "qdrant_local_path", str(tmp_path / "qdrant"))
    monkeypatch.setattr(settings, "qdrant_url", UNREACHABLE_URL)
    return monkeypatch


def test_local_mode_opens_embedded_storage(qdrant_settings):
    qdrant_settings.setattr(settings, "qdrant_mode", "local")
    client = get_qdrant_client()
    try:
        assert client.get_collections().collections == []
    finally:
        client.close()


def test_second_local_client_gets_a_clear_lock_error(qdrant_settings):
    qdrant_settings.setattr(settings, "qdrant_mode", "local")
    first = get_qdrant_client()
    try:
        with pytest.raises(QdrantConnectionError, match="in use by another process"):
            get_qdrant_client()
    finally:
        first.close()


def test_server_mode_fails_loudly_instead_of_falling_back(qdrant_settings):
    qdrant_settings.setattr(settings, "qdrant_mode", "server")
    with pytest.raises(QdrantConnectionError, match="unreachable"):
        get_qdrant_client()


def test_auto_mode_falls_back_to_local_with_warning(qdrant_settings, capsys):
    qdrant_settings.setattr(settings, "qdrant_mode", "auto")
    client = get_qdrant_client()
    try:
        assert client.get_collections().collections == []
    finally:
        client.close()
    assert "WARNING" in capsys.readouterr().out
