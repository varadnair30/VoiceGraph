"""Stage 1 — ingestion CLI: data/ -> Qdrant.

Run from the repo root (Qdrant must be up: `docker compose up -d`):

    uv run python backend/scripts/ingest.py
    uv run python backend/scripts/ingest.py --dir path/to/docs
"""

import argparse
import sys

from dotenv import load_dotenv

load_dotenv()

from app.rag.ingest import ingest
from app.rag.retriever import QdrantConnectionError


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into Qdrant")
    parser.add_argument("--dir", default=None, help="Override the data directory")
    args = parser.parse_args()

    try:
        stats = ingest(args.dir)
    except QdrantConnectionError as exc:
        sys.exit(f"[rag] {exc}")
    if stats["files"] == 0:
        print("No documents found. Drop .pdf / .md / .txt files into data/ first.")
    else:
        print(f"Ingested {stats['files']} file(s) as {stats['chunks']} chunks.")


if __name__ == "__main__":
    main()
