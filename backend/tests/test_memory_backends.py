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


class FakeCursor:
    def __init__(self, log, rows):
        self.log, self.rows = log, rows

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def execute(self, sql, params=None):
        self.log.append((" ".join(sql.split()), params))

    async def fetchall(self):
        return self.rows


class FakeConnection:
    """Enough of psycopg's AsyncConnection for PostgresTitles."""

    def __init__(self, rows=()):
        self.log: list = []
        self.rows = list(rows)

    def cursor(self):
        return FakeCursor(self.log, self.rows)

    @asynccontextmanager
    async def transaction(self):
        yield


class FakePool:
    def __init__(self, connection):
        self._connection = connection

    @asynccontextmanager
    async def connection(self):
        yield self._connection


async def test_postgres_titles_speak_postgres_through_the_savers_connection():
    from app.api.titles import PostgresTitles

    conn = FakeConnection(rows=[{"thread_id": "t1", "title": "Named"}])  # the saver's dict_row
    saver = type("Saver", (), {"conn": conn, "lock": asyncio.Lock()})()
    titles = PostgresTitles(saver)
    await titles.setup()
    await titles.set("t1", "Named")
    assert await titles.get(["t1", "t2"]) == {"t1": "Named"}
    await titles.delete(["t1"])

    sql = [entry[0] for entry in conn.log]
    assert sql[0].startswith("CREATE TABLE IF NOT EXISTS thread_titles")
    assert "ON CONFLICT (thread_id) DO UPDATE" in sql[1] and conn.log[1][1] == ("t1", "Named")
    assert conn.log[2] == ("SELECT thread_id, title FROM thread_titles WHERE thread_id = ANY(%s)", (["t1", "t2"],))
    assert conn.log[3] == ("DELETE FROM thread_titles WHERE thread_id = ANY(%s)", (["t1"],))

    pooled = FakeConnection(rows=[("t9", "From a pool")])  # tuples work too
    pool_saver = type("Saver", (), {"conn": FakePool(pooled), "lock": asyncio.Lock()})()
    assert await PostgresTitles(pool_saver).get(["t9"]) == {"t9": "From a pool"}


def test_each_saver_gets_its_own_kind_of_title_store():
    from app.api.titles import MemoryTitles, PostgresTitles, SqliteTitles, titles_for

    AsyncPostgresSaver = type("AsyncPostgresSaver", (), {"conn": None, "lock": None})
    AsyncSqliteSaver = type("AsyncSqliteSaver", (), {"conn": None, "lock": None})
    assert isinstance(titles_for(AsyncPostgresSaver()), PostgresTitles)
    assert isinstance(titles_for(AsyncSqliteSaver()), SqliteTitles)
    assert isinstance(titles_for(object()), MemoryTitles)
