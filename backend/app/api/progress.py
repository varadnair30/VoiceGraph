"""Stage 7: ingestion progress, live — for the web UI's progress bar.

Parsing a long PDF through the cloud parser takes minutes, and an upload's
POST only answers once the whole sync is done. Meanwhile the parser, the
corpus describer and ingest() publish small events here:

    {"file": "offer.pdf", "stage": "parsing", "done": 10, "total": 19}
    {"file": "offer.pdf", "stage": "describing"}
    {"stage": "embedding", "chunks": 79}
    {"stage": "done", "added": 79, "removed": 0}

and GET /documents/progress streams them (SSE) to every open browser tab.

They're published from worker threads (ingestion runs off the event loop),
so publish() hands each event to the loop with call_soon_threadsafe. A tab
that connects mid-sync first gets the latest event per file, then live ones.
"""

import asyncio
import time
from collections.abc import AsyncIterator


class ProgressHub:
    def __init__(self):
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[asyncio.Queue] = set()
        self._latest: dict[str, dict] = {}  # per file ("" for whole-sync stages), cleared when a sync ends

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def publish(self, event: dict) -> None:
        """Thread-safe; a no-op until bound to a loop (CLI ingestion)."""
        if self._loop is None or self._loop.is_closed():
            return
        event = {**event, "at": time.time()}
        self._loop.call_soon_threadsafe(self._deliver, event)

    def _deliver(self, event: dict) -> None:
        if event["stage"] == "done":
            self._latest.clear()
        else:
            self._latest[event.get("file", "")] = event
        for queue in self._subscribers:
            queue.put_nowait(event)

    async def subscribe(self) -> AsyncIterator[dict]:
        queue: asyncio.Queue = asyncio.Queue()
        for event in self._latest.values():
            queue.put_nowait(event)
        self._subscribers.add(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self._subscribers.discard(queue)
