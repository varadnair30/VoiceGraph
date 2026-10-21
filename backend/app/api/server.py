"""Stage 5: the graph over HTTP — FastAPI + Server-Sent Events.

    POST /chat                   {question, thread_id?}  -> SSE stream of a turn
    POST /threads/{id}/resume    {approved: bool}        -> SSE stream of the rest of a paused turn
    GET  /threads/{id}                                   -> history + pending web-search gate
    GET  /threads                                        -> recent conversations, newest first (Stage 7)
    PATCH /threads/{id}           {title}                -> rename (null/blank: back to the first question)
    DELETE /threads/{id}                                 -> forget a conversation (Stage 7)
    POST /threads/delete          {thread_ids: [...]}    -> forget several; busy/missing ones are skipped, named
    GET  /health
    WS   /voice?thread_id=&barge_in=   browser voice: mic PCM in, TTS PCM + turn events out (Stage 7, app/voice/web.py)

    Documents (Stage 5b — data/ over HTTP; see app/rag/documents.py):
    POST   /documents                multipart: file, description? -> parse status + reconciled description
    GET    /documents                                              -> every document's status
    PUT    /documents/{name}/description  {description}            -> re-reconciled description
    DELETE /documents/{name}                                       -> file, chunks and description removed
    GET    /documents/progress       SSE: parsing / describing / embedding progress (Stage 7, app/api/progress.py)
  Each change runs a forced sync before responding, so the response already
  shows how the file was parsed and any "your description doesn't match"
  warning. Uploads can take a while with cloud parsing (paid once — cached).

Every stream starts with {"type": "thread", "thread_id"} — a POST that
creates a thread has no other way to tell the client which id to resume.
Event types and their meaning: app/api/events.py.

Runs are DECOUPLED from responses. Each run is a background task feeding a
queue; the SSE response only reads that queue. When a client disconnects,
sse-starlette cancels the RESPONSE, not the run: the graph finishes, the
checkpointer persists it, and GET /threads/{id} returns the answer. (Had the
stream iterated graph.astream directly, a closed browser tab would cancel
the graph mid-node.) The same task owns the per-thread busy flag, so a
thread stays busy (409) until its run has really ended.

Errors are JSON `{"detail": {"code", "message"}}` with distinct codes:
  404 thread_not_found     resume/get on a thread with no checkpoint
  409 thread_busy          a run on this thread is still in progress
  409 nothing_to_resume    resume, but the thread isn't paused at the gate
  409 pending_web_search   a new question while the thread waits at the gate
                           (answer it via /resume first — same rule as chat.py)
  400 bad_filename / 404 document_not_found / 413 too_large / 415 unsupported_type

Concurrency: different threads run in parallel. Graph nodes are sync and
LangGraph runs them on worker threads, so every Qdrant access shares one
lock (LockedRetriever + AutoSync) — embedded Qdrant is an in-process data
structure, not a server. Server mode doesn't need it; it costs nothing there.

The checkpointer (AsyncSqliteSaver, or AsyncPostgresSaver with DATABASE_URL —
app/memory.py) is an async context manager, entered in the lifespan and kept
for the app's lifetime. Shutdown waits for in-flight runs before it closes.
"""

import asyncio
import json
import re
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command
from pydantic import BaseModel, Field, StrictBool
from sse_starlette import EventSourceResponse

from app.api.events import TurnTelemetry, summarize_state
from app.api.progress import ProgressHub
from app.api.titles import MAX_TITLE, ThreadTitles, clean_title, titles_for
from app.config import settings
from app.memory import describe, open_async_checkpointer
from app.rag.documents import DocumentError, DocumentService
from app.voice.web import WebVoiceConfig, run_web_voice

STREAM_MODES = ["updates", "messages", "values"]
# Only pages served from this machine may use the API. CORS covers fetch; a
# WebSocket is NOT subject to CORS, so /voice checks the Origin itself —
# otherwise any website you visit could open ws://127.0.0.1:8000/voice.
LOCAL_ORIGIN = r"http://(localhost|127\.0\.0\.1)(:\d+)?"

@dataclass
class AppRuntime:
    graph: object
    before_run: Callable[[], None] | None = None  # e.g. sync data/ before each turn
    documents: DocumentService | None = None  # /documents endpoints; None -> 503
    chunk_texts: Callable[[], list[str]] | None = None  # stored chunk text (voice keyterms)
    progress: ProgressHub | None = None  # ingestion progress for GET /documents/progress
    voice: WebVoiceConfig | None = None  # WS /voice; None -> "voice unavailable"


# (checkpointer) -> AppRuntime
RuntimeFactory = Callable[[BaseCheckpointSaver], AppRuntime]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    thread_id: str | None = None


class DescriptionRequest(BaseModel):
    description: str | None = None  # null/empty clears it


class RenameRequest(BaseModel):
    title: str | None = None  # null or blank: back to the automatic title


class BulkDeleteRequest(BaseModel):
    thread_ids: list[str] = Field(min_length=1, max_length=200)


class ResumeRequest(BaseModel):
    # StrictBool: "yes"/1 are rejected (422), not coerced — the gate fails closed.
    approved: StrictBool


def api_error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


class RunRegistry:
    """At most one run per thread; runs outlive the requests that started them."""

    def __init__(self, graph, before_run: Callable[[], None] | None = None):
        self.graph = graph
        self.before_run = before_run
        self._running: dict[str, asyncio.Task] = {}

    def is_running(self, thread_id: str) -> bool:
        return thread_id in self._running

    def start(self, thread_id: str, graph_input, typed_question: str = "") -> asyncio.Queue:
        # No await between the check and the insert: atomic on the event loop.
        if thread_id in self._running:
            raise api_error(409, "thread_busy", f"Thread {thread_id} is still running a turn.")
        queue: asyncio.Queue = asyncio.Queue()  # unbounded: a gone client never blocks the run
        self._running[thread_id] = asyncio.create_task(
            self._run(thread_id, graph_input, typed_question, queue)
        )
        return queue

    async def _run(self, thread_id: str, graph_input, typed_question: str, queue: asyncio.Queue):
        try:
            if self.before_run is not None:
                await asyncio.to_thread(self.before_run)
            telemetry = TurnTelemetry(typed_question)
            async for mode, chunk in self.graph.astream(
                graph_input, thread_config(thread_id), stream_mode=STREAM_MODES
            ):
                for event in telemetry.feed(mode, chunk):
                    queue.put_nowait(event)
            for event in telemetry.finish():
                queue.put_nowait(event)
        except Exception as exc:  # noqa: BLE001 — reported to the client, not raised into the void
            queue.put_nowait({"type": "error", "error": type(exc).__name__, "message": str(exc)})
        finally:
            # Free the thread BEFORE the end-of-stream marker, so a client that
            # sends its next request the moment the stream ends isn't told "busy".
            if self._running.get(thread_id) is asyncio.current_task():
                del self._running[thread_id]
            queue.put_nowait(None)

    def hold(self, thread_id: str) -> None:
        """Mark a thread busy for a run started elsewhere (a voice session)."""
        if thread_id in self._running:
            raise api_error(409, "thread_busy", f"Thread {thread_id} is still running a turn.")
        self._running[thread_id] = asyncio.current_task()

    def release(self, thread_id: str) -> None:
        self._running.pop(thread_id, None)

    async def wait(self, thread_id: str) -> None:
        task = self._running.get(thread_id)
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    async def drain(self) -> None:
        await asyncio.gather(*self._running.values(), return_exceptions=True)


def auto_title(messages: list) -> str | None:
    """A conversation's automatic title: its first question, shortened."""
    questions = [m.content for m in messages if m.type == "human"]
    if not questions:
        return None
    first = questions[0]
    return first if len(first) <= MAX_TITLE else first[: MAX_TITLE - 1] + "…"


async def list_threads(
    checkpointer: BaseCheckpointSaver, titles: ThreadTitles | None = None, limit: int = 50, scan: int = 5000
) -> list[dict]:
    """Recent conversations, newest first. Checkpoint ids are time-ordered,
    so the first checkpoint seen for a thread is its latest state; its saved
    messages give the title (the first question) without loading each thread.
    A name the user gave it (app/api/titles.py) replaces that title — and
    never changes the order: only new messages do."""
    threads: dict[str, dict] = {}
    async for item in checkpointer.alist(None, limit=scan):
        configurable = item.config["configurable"]
        thread_id = configurable["thread_id"]
        if thread_id in threads or configurable.get("checkpoint_ns"):
            continue
        messages = item.checkpoint.get("channel_values", {}).get("messages", [])
        title = auto_title(messages)
        if title is None:
            continue  # nothing asked yet
        threads[thread_id] = {
            "thread_id": thread_id,
            "title": title,
            "renamed": False,
            "turns": sum(m.type == "human" for m in messages),
            "updated_at": item.checkpoint.get("ts"),
        }
        if len(threads) >= limit:
            break
    if titles is not None:
        for thread_id, title in (await titles.get(list(threads))).items():
            threads[thread_id].update(title=title, renamed=True)
    return list(threads.values())


async def sse(thread_id: str, queue: asyncio.Queue) -> AsyncIterator[dict]:
    yield {"event": "thread", "data": json.dumps({"type": "thread", "thread_id": thread_id})}
    while (event := await queue.get()) is not None:
        yield {"event": event["type"], "data": json.dumps(event)}


def production_runtime(checkpointer: BaseCheckpointSaver) -> AppRuntime:
    """The real wiring: Qdrant + OpenAI (+ Tavily when TAVILY_API_KEY is set)."""
    from app.graph.build import build_graph
    from app.graph.nodes.web_search import make_tavily_searcher
    from app.rag.ingest import AutoSync, stored_texts, sync_report
    from app.rag.retriever import LockedRetriever, get_qdrant_client, get_vector_store

    lock = threading.Lock()
    client = get_qdrant_client()
    auto_sync = AutoSync(client)
    hub = ProgressHub()  # bound to the event loop by the app's lifespan
    auto_sync.progress = auto_sync.parser.progress = hub.publish
    if auto_sync.corpus is not None:
        auto_sync.corpus.progress = hub.publish
    for line in sync_report(auto_sync()):  # creates the collection before the store opens
        print(f"[sync] {line}")

    def sync(force: bool = False) -> dict | None:
        # One lock for every Qdrant access: chat turns, uploads, retrieval.
        with lock:
            stats = auto_sync(force=force)
        if stats and (stats["added"] or stats["removed"] or force):
            for line in sync_report(stats):
                print(f"[sync] updated — {line}")
        return stats

    searcher = None
    if settings.tavily_api_key:
        searcher = make_tavily_searcher(settings.tavily_api_key, settings.web_search_max_results)
    graph = build_graph(
        retriever=LockedRetriever(get_vector_store(client), lock),
        checkpointer=checkpointer,
        searcher=searcher,
    )
    documents = DocumentService(
        settings.data_dir,
        sync=sync,
        parser=auto_sync.parser,
        corpus=auto_sync.corpus,
        max_bytes=settings.max_upload_mb * 1024 * 1024,
    )
    def chunk_texts() -> list[str]:
        with lock:
            return stored_texts(client)

    voice = None
    if settings.deepgram_api_key:
        from app.voice.web import production_web_voice

        voice = production_web_voice(chunk_texts)
    return AppRuntime(
        graph, before_run=lambda: sync(False), documents=documents, chunk_texts=chunk_texts, progress=hub,
        voice=voice,
    )


def create_app(runtime_factory: RuntimeFactory | None = None, checkpoint_db: str | None = None) -> FastAPI:
    """App factory. Tests pass a `runtime_factory` built from fakes and a temp
    `checkpoint_db` (always SQLite); `uvicorn --factory` calls it with no
    arguments (SQLite, or Postgres when DATABASE_URL is set)."""
    factory = runtime_factory or production_runtime
    database_url = "" if checkpoint_db else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if checkpoint_db is None:
            print(f"[memory] conversations in {describe()}")
        async with open_async_checkpointer(checkpoint_db, database_url) as checkpointer:
            runtime = factory(checkpointer)
            app.state.checkpointer = checkpointer
            app.state.titles = titles_for(checkpointer)
            await app.state.titles.setup()
            app.state.progress = runtime.progress or ProgressHub()
            app.state.progress.bind(asyncio.get_running_loop())
            app.state.graph = runtime.graph
            app.state.before_run = runtime.before_run
            app.state.voice = runtime.voice
            app.state.registry = RunRegistry(runtime.graph, runtime.before_run)
            app.state.documents = runtime.documents
            yield
            await app.state.registry.drain()

    app = FastAPI(title="VoiceGraph", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=LOCAL_ORIGIN,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health(request: Request) -> dict:
        return {"status": "ok", "voice": request.app.state.voice is not None}

    @app.websocket("/voice")
    async def voice(websocket: WebSocket, thread_id: str | None = None, barge_in: bool = False):
        origin = websocket.headers.get("origin")
        if origin and not re.fullmatch(LOCAL_ORIGIN, origin):
            await websocket.close(code=1008)  # policy violation: not a local page
            return
        await websocket.accept()
        state = websocket.app.state

        async def refuse(code: str, message: str) -> None:
            await websocket.send_json({"type": "error", "code": code, "message": message})
            await websocket.close()

        if state.voice is None:
            return await refuse("voice_unavailable", "Voice needs DEEPGRAM_API_KEY in the server's .env.")
        thread_id = thread_id or uuid.uuid4().hex
        try:
            state.registry.hold(thread_id)
        except HTTPException as exc:
            return await refuse(exc.detail["code"], exc.detail["message"])
        try:
            await run_web_voice(
                websocket, state.voice, state.graph, thread_id, barge_in=barge_in, before_turn=state.before_run
            )
        finally:
            state.registry.release(thread_id)
        try:
            await websocket.close()
        except (RuntimeError, WebSocketDisconnect):
            pass  # the browser already closed it

    def documents_of(request: Request) -> DocumentService:
        service = request.app.state.documents
        if service is None:
            raise api_error(503, "documents_unavailable", "Document management is not enabled.")
        return service

    async def run_documents(call, *args):
        # Blocking work (parsing, embedding, LLM descriptions) off the event loop.
        try:
            return await asyncio.to_thread(call, *args)
        except DocumentError as exc:
            raise api_error(exc.status, exc.code, exc.message) from exc

    @app.get("/documents/progress")
    async def document_progress(request: Request):
        hub: ProgressHub = request.app.state.progress

        async def events():
            async for event in hub.subscribe():
                yield {"event": "progress", "data": json.dumps(event)}

        return EventSourceResponse(events())

    @app.get("/documents")
    async def list_documents(request: Request) -> dict:
        return {"documents": await run_documents(documents_of(request).list_all)}

    @app.post("/documents")
    async def upload_document(
        request: Request,
        file: UploadFile = File(...),
        description: str | None = Form(None),
    ) -> dict:
        service = documents_of(request)
        content = await file.read(service.max_bytes + 1)  # one byte over is enough to refuse
        return await run_documents(service.save, file.filename or "", content, description)

    @app.put("/documents/{name}/description")
    async def describe_document(name: str, body: DescriptionRequest, request: Request) -> dict:
        return await run_documents(documents_of(request).set_description, name, body.description)

    @app.delete("/documents/{name}")
    async def delete_document(name: str, request: Request) -> dict:
        await run_documents(documents_of(request).delete, name)
        return {"deleted": name}

    @app.post("/chat")
    async def chat(body: ChatRequest, request: Request):
        registry: RunRegistry = request.app.state.registry
        thread_id = body.thread_id or uuid.uuid4().hex
        if registry.is_running(thread_id):
            raise api_error(409, "thread_busy", f"Thread {thread_id} is still running a turn.")
        snapshot = await request.app.state.graph.aget_state(thread_config(thread_id))
        if snapshot.interrupts:
            raise api_error(
                409,
                "pending_web_search",
                f"Thread {thread_id} is waiting for an answer to a web-search proposal: "
                f"POST /threads/{thread_id}/resume first.",
            )
        queue = registry.start(
            thread_id, {"messages": [HumanMessage(content=body.question)]}, body.question
        )
        return EventSourceResponse(sse(thread_id, queue))

    @app.post("/threads/{thread_id}/resume")
    async def resume(thread_id: str, body: ResumeRequest, request: Request):
        registry: RunRegistry = request.app.state.registry
        if registry.is_running(thread_id):
            raise api_error(409, "thread_busy", f"Thread {thread_id} is still running a turn.")
        snapshot = await request.app.state.graph.aget_state(thread_config(thread_id))
        if not snapshot.values:
            raise api_error(404, "thread_not_found", f"No conversation with id {thread_id}.")
        if not snapshot.interrupts:
            raise api_error(
                409, "nothing_to_resume", f"Thread {thread_id} isn't waiting at the web-search gate."
            )
        queue = registry.start(
            thread_id, Command(resume=body.approved), snapshot.values.get("question", "")
        )
        return EventSourceResponse(sse(thread_id, queue))

    @app.get("/threads")
    async def threads(request: Request, limit: int = 50) -> dict:
        state = request.app.state
        return {"threads": await list_threads(state.checkpointer, state.titles, limit=max(1, min(limit, 200)))}

    async def forget(state, thread_id: str) -> HTTPException | None:
        """Delete one conversation and its name; returns why it couldn't be."""
        if state.registry.is_running(thread_id):
            return api_error(409, "thread_busy", f"Thread {thread_id} is still running a turn.")
        snapshot = await state.graph.aget_state(thread_config(thread_id))
        if not snapshot.values:
            return api_error(404, "thread_not_found", f"No conversation with id {thread_id}.")
        await state.checkpointer.adelete_thread(thread_id)
        await state.titles.delete([thread_id])
        return None

    @app.delete("/threads/{thread_id}")
    async def delete_thread(thread_id: str, request: Request) -> dict:
        if (problem := await forget(request.app.state, thread_id)) is not None:
            raise problem
        return {"deleted": thread_id}

    @app.post("/threads/delete")
    async def delete_threads(body: BulkDeleteRequest, request: Request) -> dict:
        deleted, skipped = [], []
        for thread_id in dict.fromkeys(body.thread_ids):  # each once, in order
            problem = await forget(request.app.state, thread_id)
            if problem is None:
                deleted.append(thread_id)
            else:
                skipped.append({"thread_id": thread_id, **problem.detail})
        return {"deleted": deleted, "skipped": skipped}

    @app.patch("/threads/{thread_id}")
    async def rename_thread(thread_id: str, body: RenameRequest, request: Request) -> dict:
        state = request.app.state
        snapshot = await state.graph.aget_state(thread_config(thread_id))
        if not snapshot.values:
            raise api_error(404, "thread_not_found", f"No conversation with id {thread_id}.")
        title = clean_title(body.title)
        if title is not None and len(title) > MAX_TITLE:
            raise api_error(422, "title_too_long", f"A name can be at most {MAX_TITLE} characters.")
        if title is None:
            await state.titles.delete([thread_id])
            return {"thread_id": thread_id, "title": auto_title(snapshot.values.get("messages", [])), "renamed": False}
        await state.titles.set(thread_id, title)
        return {"thread_id": thread_id, "title": title, "renamed": True}

    @app.get("/threads/{thread_id}")
    async def get_thread(thread_id: str, request: Request) -> dict:
        snapshot = await request.app.state.graph.aget_state(thread_config(thread_id))
        if not snapshot.values:
            raise api_error(404, "thread_not_found", f"No conversation with id {thread_id}.")
        values = snapshot.values
        pending = snapshot.interrupts[0].value if snapshot.interrupts else None
        has_answer = any(m.type == "ai" for m in values.get("messages", []))
        return {
            "thread_id": thread_id,
            "running": request.app.state.registry.is_running(thread_id),
            "messages": [
                {"role": "user" if m.type == "human" else "assistant", "content": m.content}
                for m in values.get("messages", [])
            ],
            # A reloaded browser re-renders the gate from this.
            "pending": pending,
            # Mid-pause the last answer belongs to the PREVIOUS turn, so omit it.
            "last": summarize_state(values) if has_answer and pending is None else None,
        }

    return app
