"""Stage 1 — ingestion CLI: sync data/ into Qdrant.

Run from the repo root:

    uv run python backend/scripts/ingest.py
    uv run python backend/scripts/ingest.py --dir path/to/docs
    uv run python backend/scripts/ingest.py --reset

The collection mirrors the folder: only new or changed chunks are embedded,
and chunks of edited or deleted files are removed. Re-running with no
changes costs nothing. chat.py also syncs automatically, so this script is
mainly for bulk loads and --reset.
"""

import argparse
import sys

from dotenv import load_dotenv

load_dotenv()

from app.rag.corpus import default_corpus_store
from app.rag.ingest import EmbeddingModelMismatchError, ingest, sync_report
from app.rag.retriever import QdrantConnectionError


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync documents into Qdrant")
    parser.add_argument(
        "--dir",
        default=None,
        help="Folder to mirror (default: data/). Chunks from files NOT in "
        "this folder are removed from the collection.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the collection and re-embed everything from scratch",
    )
    args = parser.parse_args()

    try:
        stats = ingest(args.dir, corpus=default_corpus_store(), reset=args.reset)
    except (QdrantConnectionError, EmbeddingModelMismatchError) as exc:
        sys.exit(f"[rag] {exc}")
    if stats["files"] == 0:
        print(
            "No documents found — the collection is now empty. "
            "Drop .pdf / .docx / .pptx / .doc / .csv / .md / .txt files into data/ and re-run."
        )
    else:
        print("Synced " + "\n  ".join(sync_report(stats)))


if __name__ == "__main__":
    main()
