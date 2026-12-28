"""Stage 8 — run the golden evaluation set: does VoiceGraph still behave?

    uv run python backend/scripts/eval.py                    # all cases
    uv run python backend/scripts/eval.py --only followup    # a category, or case ids
    uv run python backend/scripts/eval.py --min-pass 0.9     # exit 1 below 90% (CI)

The real graph and real models (OpenAI) run over SAMPLE documents only
(evals/docs: a fictional company + LangGraph notes) — never your data/:
everything lives under .voicegraph/eval/ with its own Qdrant collection,
parse cache and corpus description. Parsing is local (no Unstructured), and
the web search is a stub that is never called: a question that ends at the
web-search gate is scored as "web_gate" right there.

Cost: ~32 questions x ~4 LLM calls, 1-2 US cents per run with gpt-6-luna;
embeddings of the sample documents are paid once (reused while they don't change).

Its vectors live in their OWN embedded Qdrant folder (.voicegraph/eval/qdrant),
never .qdrant_local: an embedded folder can be opened by one process at a
time, so sharing it meant stopping serve.py / voice.py before every eval run
(seen in practice). Now it runs alongside them, and can't touch your index.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVALS = ROOT / "evals"
WORK = ROOT / ".voicegraph" / "eval"

# Isolation BEFORE the app reads its settings (load_dotenv never overrides these).
os.environ.update({
    "DATA_DIR": str(WORK / "data"),
    "QDRANT_MODE": "local",
    "QDRANT_LOCAL_PATH": str(WORK / "qdrant"),
    "QDRANT_COLLECTION": "voicegraph_eval",
    "PARSE_CACHE_DIR": str(WORK / "parse_cache"),
    "CORPUS_FILE": str(WORK / "corpus.json"),
    "CORPUS_DESCRIPTION": "",
    "UNSTRUCTURED_API_KEY": "",
})

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from app.api.events import TurnTelemetry  # noqa: E402
from app.evals import load_cases, outcome_from_events, score, summarize  # noqa: E402
from app.graph.build import build_graph  # noqa: E402
from app.rag.ingest import AutoSync, sync_report  # noqa: E402
from app.rag.retriever import get_qdrant_client, get_retriever  # noqa: E402

STREAM_MODES = ["updates", "messages", "values"]


def mirror_documents() -> None:
    """WORK/data = evals/docs exactly (added, changed and removed files)."""
    target = WORK / "data"
    target.mkdir(parents=True, exist_ok=True)
    wanted = {path.name for path in (EVALS / "docs").iterdir() if path.is_file()}
    for path in target.iterdir():
        if path.name not in wanted:
            path.unlink()
    for name in wanted:
        source, copy = EVALS / "docs" / name, target / name
        if not copy.exists() or copy.read_bytes() != source.read_bytes():
            shutil.copyfile(source, copy)


async def run_turn(graph, thread_id: str, question: str) -> tuple[list[dict], float]:
    telemetry = TurnTelemetry(question)
    events: list[dict] = []
    started = time.perf_counter()
    async for mode, chunk in graph.astream(
        {"messages": [HumanMessage(content=question)]},
        {"configurable": {"thread_id": thread_id}},
        stream_mode=STREAM_MODES,
    ):
        events += telemetry.feed(mode, chunk)
    events += telemetry.finish()
    return events, time.perf_counter() - started


async def main(args: argparse.Namespace) -> int:
    cases = load_cases(EVALS / "golden.jsonl")
    if args.only:
        cases = [c for c in cases if c.id in args.only or c.category in args.only]
    mirror_documents()
    client = get_qdrant_client()
    for line in sync_report(AutoSync(client)()):
        print(f"[sync] {line}")
    graph = build_graph(
        retriever=get_retriever(client),
        checkpointer=InMemorySaver(),
        searcher=lambda query: [],  # never called: runs stop at the gate's interrupt()
    )

    results = []
    for case in cases:
        thread_id = f"{case.id}-{uuid.uuid4().hex[:6]}"
        try:
            for earlier in case.history:
                await run_turn(graph, thread_id, earlier)
            events, seconds = await run_turn(graph, thread_id, case.question)
        except Exception as exc:  # noqa: BLE001 — a crash is a failed case, not a crashed run
            events, seconds = [{"type": "error", "message": f"{type(exc).__name__}: {exc}"}], 0.0
        result = score(case, outcome_from_events(events, seconds))
        results.append(result)
        mark = "PASS" if result.passed else "FAIL"
        print(f"{mark}  {case.id:26} {result.outcome.behaviour:10} {seconds:5.1f}s")
        for failure in result.failures:
            print(f"        - {failure}")
        if not result.passed and args.verbose:
            print(f"        answer: {result.outcome.answer[:300]}")

    summary = summarize(results)
    print(f"\n{summary['passed']}/{summary['total']} passed")
    for category, (passed, total) in summary["by_category"].items():
        print(f"  {category:12} {passed}/{total}")
    print(
        f"  median {summary['median_seconds']}s per question, first token {summary['median_time_to_first_token']}s; "
        f"retrieval retried on {summary['retried_retrieval']}, answer regenerated on {summary['regenerated']}"
    )

    report = WORK / "results" / time.strftime("%Y%m%d-%H%M%S.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({
        "summary": summary,
        "results": [
            {"id": r.case.id, "passed": r.passed, "failures": r.failures, **vars(r.outcome)} for r in results
        ],
    }, indent=2), encoding="utf-8")
    print(f"  report: {report.relative_to(ROOT)}")
    client.close()
    return 0 if summary["total"] and summary["passed"] / summary["total"] >= args.min_pass else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run VoiceGraph's golden evaluation set")
    parser.add_argument("--only", nargs="*", help="case ids or categories to run")
    parser.add_argument("--min-pass", type=float, default=0.0, help="exit 1 below this pass rate (0-1)")
    parser.add_argument("--verbose", "-v", action="store_true", help="print the answer of failed cases")
    sys.exit(asyncio.run(main(parser.parse_args())))
