"""Stage 1 — terminal chat over the RAG graph: retrieve -> generate.

Run from the repo root (Qdrant must be up and data ingested):

    docker compose up -d
    uv run python backend/scripts/ingest.py
    uv run python backend/scripts/chat.py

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
from app.rag.retriever import QdrantConnectionError


def main() -> None:
    try:
        graph = build_graph()
    except QdrantConnectionError as exc:
        sys.exit(f"[rag] {exc}")
    print("VoiceGraph — Stage 1: RAG (type 'exit' to quit)")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
        try:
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
