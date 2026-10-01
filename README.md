# 🎙️ VoiceGraph

A **voice-first agentic research assistant** built with LangGraph.
Speak a question → it retrieves from your uploaded documents → **self-corrects
when retrieval is weak** (cyclic re-retrieval) → **asks your permission before
falling back to web search** (durable human-in-the-loop) → speaks the answer
back with citations.

> Built to learn LangGraph properly, node by node — cycles, reflection,
> checkpointed multi-turn memory, `interrupt()` gates, and streaming node
> telemetry — on top of a latency-engineered voice pipeline (raw Deepgram +
> ElevenLabs, no voice-platform middleman).

## Architecture (target)

```
🎤 voice in                                          🔊 voice out
    │                                                      ▲
    ▼                                                      │
Deepgram STT ──► ┌──────────── LangGraph ──────────────────────┐ ──► ElevenLabs TTS
                 │  retrieve ──► grade_documents               │
                 │     ▲              │                        │
                 │     │        relevant? ──no──► transform_query (cycle 1, capped)
                 │     │              │yes                     │
                 │     │              ▼                        │
                 │     │          generate ──► reflect (cycle 2, capped)
                 │     │              │                        │
                 │     │   still failing after N retries?      │
                 │     │              ▼                        │
                 │     │   ⏸ interrupt() ──► "search the web?" │
                 │     │        approve ──► web_search (Tavily)│
                 │     │        reject  ──► graceful refusal   │
                 └─────────────────────────────────────────────┘
   SqliteSaver → PostgresSaver (checkpoints) · LangSmith (traces)
   FastAPI + SSE (node telemetry + token stream) · React UI
```

**Latency is a first-class requirement, not an afterthought.** Voice turns
have a ~1–2s silence budget, but a cyclic agent graph makes the number of
LLM calls per utterance variable (2 on a clean hit, 4–6 on a retry path).
The mitigation design: sentence-level streaming from `generate` straight
into ElevenLabs websocket TTS, pre-baked filler audio when the graph enters
a retry cycle, and a per-request time budget with graceful degradation to
text. Fallbacks degrade **by decision inside the graph** (visible as edges
in LangSmith traces) and **by detection at the infrastructure layer**.

## Roadmap

| Stage | Build | LangGraph concept | Status |
|---|---|---|---|
| 0 | Single-node graph, terminal chat | State, nodes, reducers, `compile()`/`invoke()` | ✅ |
| 1 | Ingestion → Qdrant; `retrieve → generate` with citations | Multi-node composition | ✅ |
| 2 | `grade_documents` + `transform_query` loop (capped) | **Conditional edges + cycles** | ✅ |
| 3a | SqliteSaver + `thread_id`; `contextualize_question` for follow-ups + clarify gate (asks back on vague questions) | Checkpointers, threads, per-turn state | ✅ |
| 3b | `reflect` node (answer critic, critique-informed capped regeneration) | Reflection — the second cycle | ✅ |
| 4 | `interrupt()` human gate → Tavily web search (survives process restarts) | Durable human-in-the-loop (`interrupt()` + `Command`) | ✅ |
| 5 | FastAPI `/chat` + `astream_events` → SSE | Streaming, async invocation | ⬜ |
| 6 | Deepgram streaming STT + sentence-streamed ElevenLabs TTS + filler audio | I/O-agnostic graph; latency engineering | ⬜ |
| 7 | React UI (mic, transcript, live node status, threads) | Consuming the event stream | ⬜ |
| 8 | Postgres, golden eval set, Docker, deploy | Eval-driven regression safety | ⬜ |

## Setup

Requires: [uv](https://docs.astral.sh/uv/) (Python 3.12 is uv-managed and
already pinned via `.python-version` — your system Python is never touched).

```powershell
uv sync                 # creates .venv with Python 3.12 + locked deps
copy .env.example .env  # then fill in OPENAI_API_KEY (and LangSmith keys)
uv run pytest           # offline, mocked — no API key needed

# Stage 1: RAG
docker compose up -d                        # Qdrant (optional — see note below)
uv run python backend/scripts/ingest.py     # sync data/ -> Qdrant (only new/changed chunks are embedded)
uv run python backend/scripts/chat.py       # terminal RAG chat with citations (auto-syncs data/)
uv run python backend/scripts/chat.py --last            # resume the most recent conversation
uv run python backend/scripts/chat.py --thread <id>     # resume a specific one (/new inside chat starts fresh)
uv run python backend/scripts/ingest.py --reset   # wipe the collection and re-embed from scratch
```

> **Incremental sync:** the collection mirrors `data/`. Each chunk's ID is a
> fingerprint of its content, so re-running embeds only what's new or edited,
> and chunks of edited/deleted files are removed. `chat.py` re-syncs on
> startup and before each question whenever `data/` changes — add, edit or
> delete a file mid-conversation and the next answer reflects it.

> **Qdrant mode** (`QDRANT_MODE` in `.env`):
> - `auto` (default) — use the Docker server; if it's unreachable, fall back
>   to Qdrant's *embedded local mode* (`.qdrant_local/`, zero Docker) with a
>   warning. The two hold **separate data**, so ingest and chat must hit the same one.
> - `server` — Docker server only; fails loudly if it's down.
> - `local` — embedded only. One process at a time: quit `chat.py` before
>   running `ingest.py`.
>
> The Docker server is the intended target from Stage 8 onward.

## Repo layout

```
backend/
├── app/
│   ├── config.py        # pydantic-settings
│   ├── graph/
│   │   ├── state.py     # AgentState — grows one field per stage
│   │   ├── build.py     # wiring + (later) checkpointer
│   │   └── nodes/       # ONE file per node
│   ├── rag/             # ingestion + Qdrant (Stage 1)
│   └── voice/           # Deepgram / ElevenLabs (Stage 6)
├── scripts/             # terminal entrypoints per stage
└── tests/               # offline, mocked
```
