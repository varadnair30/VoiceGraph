"""Stage 1 — terminal chat over the RAG graph: retrieve -> generate.

Run from the repo root:

    uv run python backend/scripts/chat.py

data/ is synced automatically — on startup and before each question, if any
file was added, edited or deleted. Only new/changed chunks are embedded, and
deleted files stop appearing in answers immediately (no restart needed).

What to observe:
  1. Each question runs START -> retrieve -> generate -> END.
  2. Answers cite chunk numbers [1], [2]... mapping to real source files.
  3. LangSmith trace shows retrieved documents in state between the nodes.
  4. Ask something NOT in your docs — the model should say it doesn't have
     enough information. That honest gap is what Stage 2's self-correction
     cycle will attack.
"""

from dotenv import load_dotenv

load_dotenv()  # must run before graph imports so LangSmith env vars apply

import sys

from langchain_core.messages import HumanMessage

from app.graph.build import build_graph
from app.rag.ingest import AutoSync, EmbeddingModelMismatchError, summarize
from app.rag.retriever import QdrantConnectionError, get_qdrant_client, get_retriever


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
    print("VoiceGraph — Stage 1: RAG (type 'exit' to quit)")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
        try:
            stats = sync()
            if stats and (stats["added"] or stats["removed"]):
                print(f"[sync] data/ changed — {summarize(stats)}")
            result = graph.invoke({"messages": [HumanMessage(content=question)]})
        except Exception as exc:  # noqa: BLE001 — CLI guardrail
            print(f"\n[error] {exc}")
            print("Is Qdrant running?  docker compose up -d")
            continue
        print(f"\nGraph: {result['messages'][-1].content}")
        sources = {doc.metadata.get("source", "?") for doc in result["documents"]}
        print(f"  (retrieved {len(result['documents'])} chunks from: {', '.join(sorted(sources))})")


if __name__ == "__main__":
    main()
