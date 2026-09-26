"""Stage 2 — terminal chat over the agentic RAG graph (self-correcting retrieval).

Run from the repo root:

    uv run python backend/scripts/chat.py

data/ is synced automatically — on startup and before each question, if any
file was added, edited or deleted. Only new/changed chunks are embedded, and
deleted files stop appearing in answers immediately (no restart needed).

Each node prints a line as it runs (graph.stream), so you can watch the loop.

What to observe:
  1. A well-phrased question: retrieve -> grade_documents -> generate, 0 retries.
  2. A vaguely-phrased one ("that thing where the graph decides where to go
     next"): grading rejects the chunks, transform_query rewrites the search,
     and the graph loops back to retrieve — the CYCLE.
  3. Something NOT in your docs: it loops until MAX_RETRIEVAL_RETRIES, then
     answers honestly that it doesn't have enough information. Never an
     infinite loop, never an improvised answer.
  4. The same path, with each chunk's grading reason, in the LangSmith trace.
"""

from dotenv import load_dotenv

load_dotenv()  # must run before graph imports so LangSmith env vars apply

import sys

import openai
from langchain_core.messages import HumanMessage
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.config import settings
from app.graph.build import build_graph
from app.rag.ingest import AutoSync, EmbeddingModelMismatchError, summarize
from app.rag.retriever import QdrantConnectionError, get_qdrant_client, get_retriever


def chunks(n: int) -> str:
    return f"{n} chunk" if n == 1 else f"{n} chunks"


def error_hint(exc: Exception) -> str | None:
    """A next step for the errors we can diagnose; None for the rest (the
    error type + message is printed either way)."""
    if isinstance(exc, openai.AuthenticationError):
        return "Check OPENAI_API_KEY in .env."
    if isinstance(exc, openai.RateLimitError):
        return "OpenAI rate limit or quota hit — check usage/billing, then retry."
    if isinstance(exc, openai.APIConnectionError):
        return "Can't reach OpenAI — check your internet connection."
    if isinstance(exc, (ResponseHandlingException, UnexpectedResponse)):
        return "Qdrant request failed — if using the server: docker compose up -d"
    return None


def run_turn(graph, question: str) -> dict:
    """Stream one question through the graph, printing each node as it runs.
    Returns the final state."""
    final, retrieved = {}, 0
    for mode, chunk in graph.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode=["updates", "values"],
    ):
        if mode == "values":
            final = chunk
            continue
        for node, update in chunk.items():
            if node == "retrieve":
                retrieved = len(update["documents"])
                print(f'  [retrieve]        "{update["search_query"]}" -> {chunks(retrieved)}')
            elif node == "grade_documents":
                print(f"  [grade_documents] {len(update['documents'])}/{retrieved} relevant")
            elif node == "transform_query":
                print(
                    f"  [transform_query] retry {update['retrieval_retries']}/"
                    f'{settings.max_retrieval_retries} -> "{update["search_query"]}"'
                )
            else:
                print(f"  [{node}]")
    return final


def main() -> None:
    try:
        # One client for both sync (writes) and retrieval (reads) — embedded
        # mode locks its folder to a single client, and sharing it means
        # deletions are visible to the next question immediately.
        client = get_qdrant_client()
        sync = AutoSync(client)
        print(f"[sync] {summarize(sync())}")
        graph = build_graph(retriever=get_retriever(client))
    except (QdrantConnectionError, EmbeddingModelMismatchError) as exc:
        sys.exit(f"[rag] {exc}")
    except openai.OpenAIError as exc:  # missing/invalid key fails here, at startup
        sys.exit(f"[openai] {type(exc).__name__}: {exc}\n{error_hint(exc) or 'Check OPENAI_API_KEY in .env.'}")
    print("VoiceGraph — Stage 2: agentic RAG (type 'exit' to quit)")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
        try:
            stats = sync()
            if stats and (stats["added"] or stats["removed"]):
                print(f"[sync] data/ changed — {summarize(stats)}")
            result = run_turn(graph, question)
        except Exception as exc:  # noqa: BLE001 — CLI guardrail
            print(f"\n[error] {type(exc).__name__}: {exc}")
            if hint := error_hint(exc):
                print(hint)
            continue
        print(f"\nGraph: {result['messages'][-1].content}")
        details = [f"retries: {result.get('retrieval_retries', 0)}"]
        if result["search_query"] != question:
            details.append(f'searched: "{result["search_query"]}"')
        sources = sorted({doc.metadata.get("source", "?") for doc in result["documents"]})
        if sources:
            relevant = chunks(len(result["documents"])).replace(" chunk", " relevant chunk")
            details.append(f"{relevant} from: {', '.join(sources)}")
        else:
            details.append("no relevant chunks found")
        print(f"  ({'; '.join(details)})")


if __name__ == "__main__":
    main()
