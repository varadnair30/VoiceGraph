"""Stage 7: the names users give conversations — stored NEXT TO them.

A conversation's automatic title is its first question (GET /threads). A
renamed one keeps the user's name in a small `thread_titles` table in the
SAME database as the checkpoints — the SQLite file, or Postgres with
DATABASE_URL — through the checkpointer's own connection and lock. So names
follow the conversations wherever they live, and the conversations
themselves (the graph's state) are never touched: renaming isn't activity,
and doesn't move a conversation up the list.

Any other saver (InMemorySaver in tests) gets an in-memory store.
"""

from contextlib import asynccontextmanager
from typing import Protocol

from langgraph.checkpoint.base import BaseCheckpointSaver

MAX_TITLE = 80


class ThreadTitles(Protocol):
    async def setup(self) -> None: ...
    async def get(self, thread_ids: list[str]) -> dict[str, str]: ...
    async def set(self, thread_id: str, title: str) -> None: ...
    async def delete(self, thread_ids: list[str]) -> None: ...


class MemoryTitles:
    def __init__(self):
        self._titles: dict[str, str] = {}

    async def setup(self) -> None:
        pass

    async def get(self, thread_ids: list[str]) -> dict[str, str]:
        return {t: self._titles[t] for t in thread_ids if t in self._titles}

    async def set(self, thread_id: str, title: str) -> None:
        self._titles[thread_id] = title

    async def delete(self, thread_ids: list[str]) -> None:
        for thread_id in thread_ids:
            self._titles.pop(thread_id, None)


class SqliteTitles:
    def __init__(self, saver):
        self.conn, self.lock = saver.conn, saver.lock

    async def setup(self) -> None:
        async with self.lock:
            await self.conn.execute(
                "CREATE TABLE IF NOT EXISTS thread_titles (thread_id TEXT PRIMARY KEY, title TEXT NOT NULL)"
            )
            await self.conn.commit()

    async def get(self, thread_ids: list[str]) -> dict[str, str]:
        if not thread_ids:
            return {}
        marks = ",".join("?" * len(thread_ids))
        async with self.lock, self.conn.execute(
            f"SELECT thread_id, title FROM thread_titles WHERE thread_id IN ({marks})", thread_ids
        ) as cursor:
            return {row[0]: row[1] for row in await cursor.fetchall()}

    async def set(self, thread_id: str, title: str) -> None:
        async with self.lock:
            await self.conn.execute(
                "INSERT INTO thread_titles (thread_id, title) VALUES (?, ?) "
                "ON CONFLICT(thread_id) DO UPDATE SET title = excluded.title",
                (thread_id, title),
            )
            await self.conn.commit()

    async def delete(self, thread_ids: list[str]) -> None:
        if not thread_ids:
            return
        marks = ",".join("?" * len(thread_ids))
        async with self.lock:
            await self.conn.execute(f"DELETE FROM thread_titles WHERE thread_id IN ({marks})", thread_ids)
            await self.conn.commit()


class PostgresTitles:
    def __init__(self, saver):
        self.saver = saver

    @asynccontextmanager
    async def _cursor(self):
        # The saver's ONE connection (memory.py opens it with from_conn_string), shared
        # under the saver's lock. (No pool branch: psycopg connections have a
        # `.connection` property too, so "has .connection" can't tell a pool apart.)
        conn = self.saver.conn
        async with self.saver.lock, conn.transaction(), conn.cursor() as cursor:
            yield cursor

    async def setup(self) -> None:
        async with self._cursor() as cursor:
            await cursor.execute(
                "CREATE TABLE IF NOT EXISTS thread_titles (thread_id TEXT PRIMARY KEY, title TEXT NOT NULL)"
            )

    async def get(self, thread_ids: list[str]) -> dict[str, str]:
        if not thread_ids:
            return {}
        async with self._cursor() as cursor:
            await cursor.execute(
                "SELECT thread_id, title FROM thread_titles WHERE thread_id = ANY(%s)", (thread_ids,)
            )
            rows = await cursor.fetchall()
        return {_field(row, 0, "thread_id"): _field(row, 1, "title") for row in rows}

    async def set(self, thread_id: str, title: str) -> None:
        async with self._cursor() as cursor:
            await cursor.execute(
                "INSERT INTO thread_titles (thread_id, title) VALUES (%s, %s) "
                "ON CONFLICT (thread_id) DO UPDATE SET title = EXCLUDED.title",
                (thread_id, title),
            )

    async def delete(self, thread_ids: list[str]) -> None:
        if thread_ids:
            async with self._cursor() as cursor:
                await cursor.execute("DELETE FROM thread_titles WHERE thread_id = ANY(%s)", (thread_ids,))


def _field(row, index: int, name: str):
    return row[name] if isinstance(row, dict) else row[index]  # dict_row (the saver's) or tuples


def titles_for(checkpointer: BaseCheckpointSaver) -> ThreadTitles:
    kind = type(checkpointer).__name__
    if kind == "AsyncSqliteSaver":
        return SqliteTitles(checkpointer)
    if kind == "AsyncPostgresSaver":
        return PostgresTitles(checkpointer)
    return MemoryTitles()


def clean_title(title: str | None) -> str | None:
    """None/blank clears a custom name (back to the first question)."""
    text = " ".join((title or "").split())
    return text or None
