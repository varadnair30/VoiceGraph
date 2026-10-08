"""Stage 5 — serve the graph over HTTP (FastAPI + Server-Sent Events).

Run from the repo root:

    uv run python backend/scripts/serve.py

Then, from another terminal (-N: print events as they arrive):

    curl -N -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
         -d '{"question": "what is a conditional edge?"}'
    curl http://127.0.0.1:8000/threads/<thread_id>
    curl -N -X POST http://127.0.0.1:8000/threads/<thread_id>/resume \
         -H "Content-Type: application/json" -d '{"approved": true}'

Binds to settings.api_host (127.0.0.1 by default — no auth yet). In embedded
Qdrant mode the server holds the storage lock, so chat.py / ingest.py can't
run at the same time; use QDRANT_MODE=server to run both.

Conversations: SQLite (CHECKPOINT_DB) unless DATABASE_URL points at Postgres
(app/memory.py) — on Windows that needs a selector event loop, set here.
"""

from dotenv import load_dotenv

load_dotenv()  # before app imports, so LangSmith env vars apply

import warnings

# LangGraph's "messages" stream re-serializes structured-output LLM replies
# (grader/critic verdicts) and pydantic warns about the `parsed` field. The
# values are correct; the warning is noise on a live voice/console session.
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

import uvicorn

from app.config import settings
from app.memory import event_loop_factory


def main() -> None:
    loop = "asyncio:SelectorEventLoop" if event_loop_factory() else "auto"
    uvicorn.run(
        "app.api.server:create_app", factory=True, host=settings.api_host, port=settings.api_port, loop=loop
    )


if __name__ == "__main__":
    main()
