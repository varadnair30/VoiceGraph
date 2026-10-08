"""Stage 8a tests — where conversations live: SQLite by default, Postgres with DATABASE_URL.

No Postgres server here: the Postgres savers are replaced by fakes that
record the URL and the setup() call. The real Postgres run is part of the
Docker stage.
"""

import asyncio
from contextlib import asynccontextmanager, contextmanager

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app import memory

pytestmark = pytest.mark.anyio
URL = "postgresql://voicegraph:s3cret@db.internal:5432/voicegraph"


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeSaver:
    def __init__(self, url):
        self.url = url
        self.set_up = False

    async def asetup(self):
        self.set_up = True


async def test_sqlite_is_the_default(tmp_path):
    async with memory.open_async_checkpointer(tmp_path / "c.db", database_url="") as saver:
        assert isinstance(saver, AsyncSqliteSaver)
    with memory.open_checkpointer(tmp_path / "c.db", database_url="") as saver:
        assert isinstance(saver, SqliteSaver)


async def test_a_database_url_selects_postgres_and_creates_its_tables(monkeypatch):
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    opened = []

    @asynccontextmanager
    async def fake_async(url):
        saver = FakeSaver(url)
        saver.setup = saver.asetup  # the async saver's setup() is awaited
        opened.append(saver)
        yield saver

    @contextmanager
    def fake_sync(url):
        saver = FakeSaver(url)
        saver.setup = lambda: setattr(saver, "set_up", True)
        opened.append(saver)
        yield saver

    monkeypatch.setattr(AsyncPostgresSaver, "from_conn_string", fake_async)
    monkeypatch.setattr(PostgresSaver, "from_conn_string", fake_sync)

    async with memory.open_async_checkpointer(database_url=URL) as saver:
        assert saver is opened[0]
    with memory.open_checkpointer(database_url=URL) as saver:
        assert saver is opened[1]

    assert [(s.url, s.set_up) for s in opened] == [(URL, True), (URL, True)]


def test_windows_needs_a_selector_loop_only_for_postgres():
    assert memory.event_loop_factory(URL, platform="win32") is asyncio.SelectorEventLoop
    assert memory.event_loop_factory("", platform="win32") is None
    assert memory.event_loop_factory(URL, platform="linux") is None


def test_logs_never_show_the_password():
    assert memory.describe(URL) == "Postgres (db.internal:5432/voicegraph)"
    assert memory.describe("").startswith("SQLite (")
