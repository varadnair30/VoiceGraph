# 🎙️ VoiceGraph

A **voice-first agentic research assistant** built with LangGraph.
Speak a question → it retrieves from your uploaded documents → **self-corrects
when retrieval is weak** (cyclic re-retrieval) → **asks your permission before
falling back to web search** (durable human-in-the-loop) → speaks the answer
back with citations.

> Built to learn LangGraph properly, node by node — cycles, reflection,
> checkpointed multi-turn memory, `interrupt()` gates, and streaming node
> telemetry — on top of a latency-engineered voice pipeline (raw Deepgram
> Flux speech-to-text and text-to-speech, Indian-English voices available —
> no voice-platform middleman).

## Architecture (target)

```
🎤 voice in                                          🔊 voice out
    │                                                      ▲
    ▼                                                      │
Deepgram Flux STT ► ┌──────────── LangGraph ───────────────────┐ ──► Deepgram Flux TTS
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
into Deepgram Flux websocket TTS, pre-baked filler audio when the graph enters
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
| 5 | FastAPI `/chat` + `astream` → SSE (node telemetry, `generate`-only tokens, retract/unverified, timings) | Streaming, async invocation | ✅ |
| 6 | Deepgram Flux STT (model turn detection) + sentence-by-sentence Flux TTS (Meena), fillers, spoken web gate, barge-in, per-turn latency report | I/O-agnostic graph; latency engineering | ✅ |
| 7 | React UI: threads, streamed answers with a live status line, documents with upload progress, browser voice over WebSocket | Consuming the event stream | ✅ |
| 8 | Postgres ✅, golden eval set ✅, Docker ✅, deploy | Eval-driven regression safety | 🟡 |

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

# Stage 5: HTTP API (FastAPI + Server-Sent Events) on 127.0.0.1:8000
uv run python backend/scripts/serve.py

# Stage 6: talk to it (DEEPGRAM_API_KEY; headphones recommended)
uv run python backend/scripts/voice.py                    # --last / --thread <id> to resume
uv run python backend/scripts/voice.py --mode streaming   # speak while generating
uv run python backend/scripts/voice.py --barge-in         # interrupt by talking (headphones!)

# Stage 7: the web app (Node 20+) — keep serve.py running, then:
cd frontend
npm install
npm run dev             # http://localhost:5173 (proxies /api to 127.0.0.1:8000)
npm test                # vitest, offline

# Stage 8: the golden evaluation set (sample documents only)
cd ..
uv run python backend/scripts/eval.py

# Stage 8c: or run everything in Docker (POSTGRES_PASSWORD in .env) — see "Docker" below
docker compose up -d --build   # http://localhost:8080
```

## Voice (Stage 6)

`backend/app/voice/` wraps the SAME graph (no graph changes): Flux STT's
model-native **EndOfTurn** starts a turn; the Stage 5 events drive what is
said. **verified** mode (default) speaks only answers `reflect` accepted;
**streaming** speaks each sentence as it's generated and says "Sorry, let me
correct that." if reflect rejects. Citations/URLs are stripped for speech
(kept on screen); "According to a web search…" stays audible. Pre-generated
**fillers** cover the wait ("Let me check your documents." on the first
search; on later turns a short filler only after 3 s of silence; "Still
looking." on a retry). The web-search gate is **spoken**;
answer yes/no — unclear replies get one re-ask, then count as no. Half-duplex
by default (mic muted while speaking); `--barge-in` with headphones.

Measured live (gpt-4o + gpt-4o-mini, Meena voice): Flux TTS first audio
~110–125 ms; Flux STT EndOfTurn ~0.6 s after you stop; first sound (filler)
~0.8 s; answer audio ~3.5 s (streaming) to ~4.5 s (verified) after you stop
speaking — the graph's own first token (~2–3 s, mostly grading) dominates.

## Evaluation (Stage 8)

`evals/golden.jsonl` — 32 questions over SAMPLE documents (`evals/docs`: a
fictional company's handbook, benefits and offices + LangGraph notes), each
with the behaviour it should lead to — `answer` (with facts that must appear,
sources that must be cited, and things that must NOT appear, like an invented
total), `clarify`, `small_talk` or `web_gate`. Categories: direct answers,
paraphrases, follow-ups, compound questions, terms the documents don't use,
vague openers, small talk, off-topic and not-in-the-documents questions.

```powershell
uv run python backend/scripts/eval.py            # ~2-3 min, a few US cents
uv run python backend/scripts/eval.py --only compound followup -v
uv run python backend/scripts/eval.py --min-pass 0.9   # exit 1 below 90%
```

It never touches your `data/`: documents, its own embedded Qdrant folder, parse
cache and corpus description live under `.voicegraph/eval/` — so it also runs
while `serve.py` or `voice.py` hold `.qdrant_local`. Parsing is local; the web
search is a stub (a run that reaches the gate is scored there). Each run
writes a JSON report to `.voicegraph/eval/results/`.

Latest: 32/32 (twice in a row). Its runs found and fixed five real issues: a
chunk found by both parts of a compound question was graded against only the
first; rewriting a first message could drop the second half of a two-part
question; "what is my CTC?" refused instead of giving the gross the documents
do state; "what is that thing where the graph decides…?" was sometimes asked
back; "what is my monthly in-hand salary?" ended at the web-search offer
instead of saying the documents only give a gross figure.

**Latency, measured with quality held fixed.** A plain follow-up is searched and
graded *while* its rewrite (an LLM call) runs; when the rewrite comes back
unchanged, that work is reused, otherwise it's dropped — so answers can't
change. On 10 follow-ups (sample documents, A/B): reused 9/10, first word of
the answer 3.5 s → 2.3 s (median). A similarity-score early exit for
off-topic questions was measured and rejected: off-topic questions scored up
to 0.14 while an answerable one ("what is my CTC?", rescued by a rephrase)
scored 0.20 — too thin a margin to promise no lost answers.

## Docker (Stage 8c)

```powershell
docker compose up -d --build     # first time / after code changes; then just `docker compose up -d`
docker compose logs -f app       # what the backend is doing
docker compose down              # stop (conversations and the index are kept in volumes)
```

| Container | What | Reachable at |
|---|---|---|
| `web` | the built web app (nginx), forwarding `/api` to the backend — SSE and the voice WebSocket included | http://localhost:8080 |
| `app` | the FastAPI backend (`backend/Dockerfile`, runs `serve.py`) | http://localhost:8000 |
| `qdrant` | vector search, as a server | localhost:6333 |
| `postgres` | conversations and their names (`DATABASE_URL`) | 127.0.0.1:5432 |

- Every port is bound to **127.0.0.1** — there's no login yet.
- `.env` is read when the containers start (never built into an image), and must
  contain `POSTGRES_PASSWORD` — any value you make up; it's set when the database is
  first created.
- `data/` (your documents) and `.voicegraph/` (parse cache, corpus description, voice
  fillers) are mounted from this folder: uploads in the web app land in your `data/`,
  and documents already parsed through the cloud aren't parsed (or paid for) again.
- Docker keeps its **own** conversations (Postgres) and index (Qdrant server): on the
  first start your documents are re-embedded, and the conversation list starts empty.
  With the stack down, running without Docker uses `checkpoints.db` and
  `.qdrant_local/`, as before. While it's up, `QDRANT_MODE=auto` on your machine finds
  its Qdrant on localhost:6333 instead, and port 8000 is the container's
  (`docker compose stop app` before running `serve.py` yourself).

## Memory backends (Stage 8)

Conversations (LangGraph checkpoints) live in a SQLite file (`CHECKPOINT_DB`)
by default. Set `DATABASE_URL=postgresql://…` and every entrypoint — the API,
`chat.py`, `voice.py` — uses Postgres instead (`backend/app/memory.py`;
tables are created on first use). Same interface either way: the gate's
`interrupt()`/resume, the thread list and deletes behave identically.

To use the Docker stack's Postgres from this machine, write `127.0.0.1` in the
URL, not `localhost`: on Windows, psycopg tries IPv6 (`::1`) first and waits
about two minutes before falling back.

## Web app (Stage 7)

`frontend/` — React + TypeScript (Vite), plain CSS, talking to the API through
`/api`. Conversations in a sidebar (reopen, delete); answers stream in word by
word under a live **status line** ("Searching your documents… → Checking which
passages are relevant… → Rephrasing the search… → Writing the answer… →
Double-checking the answer…"); each answer shows its sources, badges (from
the web / corrected after a check / couldn't fully verify) and a "How I got
this" trace with per-node timings. The web-search gate is a Yes/No card. The
documents panel uploads files with a live **progress bar** (pages read,
summarising, indexing) fed by `GET /documents/progress`.

**Voice in the browser**: the mic button streams 16 kHz PCM over a WebSocket
(`WS /voice`) to the SAME `VoiceSession` as `voice.py`; Flux TTS audio comes
back over the socket and the turn events render exactly like a typed turn
(status line, live captions, spoken web-search gate — say yes or no). The
Deepgram key never leaves the server; the browser's own echo cancellation
keeps VoiceGraph's voice out of the mic, and "Let me interrupt by talking"
turns on barge-in. Say "bye" to end. The socket only accepts pages served
from this machine (WebSockets aren't covered by CORS).

No login yet: run it on your own machine only.

## API (Stage 5)

| Endpoint | |
|---|---|
| `POST /chat` `{question, thread_id?}` | SSE stream of one turn |
| `POST /threads/{id}/resume` `{approved: bool}` | SSE stream of the rest of a turn paused at the web-search gate |
| `GET /threads/{id}` | history, `pending` gate proposal (re-render after a reload), `last` answer, `running` |
| `GET /threads` | recent conversations, newest first: `thread_id`, `title` (your name, else the first question), `renamed`, `turns`, `updated_at` |
| `DELETE /threads/{id}` | forget a conversation (and its name) |
| `POST /threads/delete` `{thread_ids}` | forget several at once; busy or unknown ones are skipped and listed |
| `PATCH /threads/{id}` `{title}` | rename (blank/null → back to the first question); stored next to the conversations, never reorders the list |
| `WS /voice?thread_id=&barge_in=` | browser voice: mic PCM in; TTS PCM, captions and turn events out (`backend/app/voice/web.py`) |
| `GET /documents/progress` | SSE: `{stage: parsing (done/total pages) \| describing \| embedding \| done, file}` while documents sync |
| `GET /health` | |
| `POST /documents` (multipart `file`, optional `description`) | upload into `data/` → parsed, embedded and described before the response, which carries the page status, the reconciled description and any mismatch warning |
| `GET /documents` | every document: pages (`full`/`degraded`/`deferred`), parsers, description |
| `PUT /documents/{name}/description` `{description}` | change "what this is about" → re-reconciled |
| `DELETE /documents/{name}` | removes the file, its chunks and its description |

Uploads accept `.pdf .docx .pptx .doc .csv .md .txt` up to `MAX_UPLOAD_MB`
(25); file names are reduced to a safe bare name inside `data/`. In
`chat.py`, `/about "<file>" <text>` does the same as the PUT; `/about` alone
lists the documents.

Every stream starts with `{"type": "thread", "thread_id"}` — that's how a
client learns the id of a thread `POST /chat` just created. Then: `node`
(one per node run), `token` (answer text from `generate` only), and either
`interrupt` (paused at the gate — the stream ends) or `final` (the
authoritative answer, with `grounded` true/false/null and per-node
`timings` + `time_to_first_token`). If reflect rejects a streamed answer,
`answer_retracted` means a correction follows; `unverified` means the
answer stands but the critic didn't accept it. Event reference:
`backend/app/api/events.py`.

```bash
curl -N -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
     -d '{"question": "what is a conditional edge?"}'
```

> **A disconnected client does NOT cancel its run.** Runs are background
> tasks; the HTTP response only reads their events. Close the tab mid-answer
> and the graph still finishes and is checkpointed — `GET /threads/{id}`
> returns the answer. One run per thread at a time (`409 thread_busy`);
> different threads run in parallel. Errors are
> `{"detail": {"code", "message"}}` — codes: `thread_not_found` (404),
> `thread_busy`, `nothing_to_resume`, `pending_web_search` (409).
>
> Localhost only by default (`API_HOST`): there's no auth yet, and every
> request spends API credit. In embedded Qdrant mode the server holds the
> storage lock, so stop it before running `chat.py`/`ingest.py` (or use
> `QDRANT_MODE=server`).

> **Incremental sync:** the collection mirrors `data/`. Each chunk's ID is a
> fingerprint of its content, so re-running embeds only what's new or edited,
> and chunks of edited/deleted files are removed. `chat.py` re-syncs on
> startup and before each question whenever `data/` changes — add, edit or
> delete a file mid-conversation and the next answer reflects it.

> **Supported files:** `.pdf`, `.docx`, `.pptx`, `.doc`, `.csv`, `.md`, `.txt`.
> Parsing is a chain (`backend/app/rag/parsers/`):
> 1. **Unstructured Transform** (optional — set `UNSTRUCTURED_API_KEY` from the
>    transform.unstructured.io dashboard) for PDF/DOCX/PPTX/DOC: layout-aware,
>    OCRs scans, tables kept as rows. Note: this sends those documents to
>    Unstructured's servers.
>    Rate limits and server errors are retried with backoff (honouring
>    `Retry-After`).
> 2. **Local fallback** (or the only path without a key): pdfplumber for PDF
>    text + tables, **RapidOCR** for scanned pages (pip-only, English),
>    python-docx, python-pptx (slides + speaker notes). CSV/MD/TXT are always
>    parsed locally — exact and free.
> 3. **Deferred**: a page that yielded no text (e.g. a scan whose OCR
>    failed, an old `.doc` without a key) isn't searchable yet — it's
>    reported, never silently dropped, and retried later.
>
> Every page records its parser and quality (`full` / `degraded` /
> `deferred`), shown in the sync summary. Parsed pages are cached in
> `.voicegraph/parse_cache/` by file content: unchanged files are never
> parsed (or billed) twice, PDFs go to the API in page batches saved as they
> finish (a failure on page 40 keeps pages 1–39), and degraded pages are
> retried every `PARSE_RETRY_MINUTES` — when the API succeeds, their chunks
> are swapped automatically.
>
> **Corpus description (what your documents are about):** built
> automatically at ingestion — gpt-4o-mini writes a one-line description per
> document (once per file version), reconciled with your own optional
> "what this is about" (your purpose/audience details are kept; if your
> description clearly doesn't match the content, the sync warns you and a
> content-based one is used). The query rewriter reads the assembled
> description at runtime, so vague questions are rewritten into YOUR
> documents' vocabulary — e.g. "what happens if I stop paying?" becomes
> "subscription cancellation policy". Stored in `.voicegraph/corpus.json`;
> setting `CORPUS_DESCRIPTION` in `.env` overrides it.
>
> ⚠️ `data/` holds YOUR documents. Commit only the sample files you mean to
> publish — never `git add -A` with personal PDFs in there.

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
│   ├── api/             # FastAPI + SSE, shared event formatter (Stage 5)
│   └── voice/           # Deepgram Flux STT/TTS (Stage 6)
├── scripts/             # terminal entrypoints per stage (+ eval.py, Stage 8)
├── tests/               # offline, mocked
└── Dockerfile           # the API image (Stage 8c)
frontend/                # React web app (Stage 7)
├── src/api/             # fetch + SSE client, event types
├── src/state/           # turn reducer (status line), conversation hook
├── src/components/      # sidebar, answer, gate card, documents panel
├── Dockerfile           # build with Node, serve with nginx (Stage 8c)
└── nginx.conf           # the web app + /api forwarded to the backend
evals/                   # golden evaluation set + its sample documents (Stage 8)
docker-compose.yml       # web + app + qdrant + postgres (Stage 8c)
```
