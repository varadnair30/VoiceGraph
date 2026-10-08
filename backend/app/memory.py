"""Stage 8: where conversations live — a SQLite file (default) or Postgres.

Every entrypoint (the API server, chat.py, voice.py) opens its checkpointer
here, so the choice is made once, in settings:

  DATABASE_URL unset    SQLite at CHECKPOINT_DB — zero setup, one machine,
                        one writer at a time. Fine for a personal assistant.
  DATABASE_URL=postgresql://user:pass@host:5432/db
                        Postgres — several processes and machines share the
                        same conversations (the Docker / deployed setup).
                        Tables are created on first use (saver.setup()).

LangGraph's savers share one interface (BaseCheckpointSaver), so nothing
else changes: interrupt()/resume, GET /threads (alist, newest first) and
DELETE /threads/{id} (adelete_thread) work the same on both.

Windows + Postgres: psycopg's async driver can't run on the Proactor event
loop that Windows (and uvicorn) use by default; `event_loop_factory()` says
to use a SelectorEventLoop instead. Linux/Docker are unaffected.
"""

import sqlite3
import sys
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.config import settings


def _url(database_url: str | None) -> str:
    return settings.database_url if database_url is None else database_url


def using_postgres(database_url: str | None = None) -> bool:
    return bool(_url(database_url))


def describe(database_url: str | None = None) -> str:
    """For startup logs — never prints the password."""
    url = _url(database_url)
    if not url:
        return f"SQLite ({settings.checkpoint_db})"
    host = url.split("@")[-1].split("?")[0]
    return f"Postgres ({host})"


@asynccontextmanager
async def open_async_checkpointer(
    sqlite_path: str | None = None, database_url: str | None = None
) -> AsyncIterator[BaseCheckpointSaver]:
    url = _url(database_url)
    if url:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        async with AsyncPostgresSaver.from_conn_string(url) as saver:
            await saver.setup()  # idempotent: creates/migrates the tables
            yield saver
        return
    async with AsyncSqliteSaver.from_conn_string(str(sqlite_path or settings.checkpoint_db)) as saver:
        yield saver


@contextmanager
def open_checkpointer(sqlite_path: str | None = None, database_url: str | None = None) -> Iterator[BaseCheckpointSaver]:
    """The synchronous saver, for chat.py's REPL."""
    url = _url(database_url)
    if url:
        from langgraph.checkpoint.postgres import PostgresSaver

        with PostgresSaver.from_conn_string(url) as saver:
            saver.setup()
            yield saver
        return
    # One long-lived connection for the whole session; check_same_thread=False
    # is safe — the saver locks it, and graph steps may run on worker threads.
    conn = sqlite3.connect(str(sqlite_path or settings.checkpoint_db), check_same_thread=False)
    try:
        yield SqliteSaver(conn)
    finally:
        conn.close()


def event_loop_factory(database_url: str | None = None, platform: str = sys.platform) -> Callable | None:
    """The asyncio loop to run on: None = the default; a SelectorEventLoop on
    Windows with Postgres (psycopg async needs it)."""
    if platform == "win32" and using_postgres(database_url):
        import asyncio

        return asyncio.SelectorEventLoop
    return None
