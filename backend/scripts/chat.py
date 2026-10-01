"""Stage 4 — terminal chat over the agentic RAG graph: memory, reflection, human gate.

Run from the repo root:

    uv run python backend/scripts/chat.py                 # new conversation
    uv run python backend/scripts/chat.py --last          # resume the most recent one
    uv run python backend/scripts/chat.py --thread <id>   # resume a specific one

While chatting: /new starts a fresh conversation, exit quits (and prints
the command to resume). Conversations are checkpointed to
settings.checkpoint_db (SQLite), keyed by thread id, so they survive
restarts.

data/ is synced automatically — on startup and before each question, if any
file was added, edited or deleted. Only new/changed chunks are embedded, and
deleted files stop appearing in answers immediately (no restart needed).

Each node prints a line as it runs (graph.stream), so you can watch the loop.

What to observe:
  1. A clear first question: contextualize_question passes it through (no
     LLM call) -> retrieve -> grade_documents -> generate -> reflect, which
     prints "grounded" — or "NOT grounded: <critique>" followed by a
     regeneration that uses the critique (at most MAX_GENERATION_RETRIES).
     Refusals ("not enough information") skip reflect.
  2. A follow-up ("how does it avoid infinite loops?"): contextualize
     rewrites it into a standalone question BEFORE retrieval.
  3. Quit, relaunch with --last: follow-ups still resolve — the history
     came back from SQLite.
  4. /new, then "what is it used for?": nothing for "it" to refer to, so the
     graph ASKS BACK instead of searching. Reply ("the checkpointer") and
     the next turn resolves the original question.
  5. Something not in your docs ("what is the capital of Australia?"): the
     retrieval cycle hits its cap and — with TAVILY_API_KEY set — the graph
     PAUSES on interrupt() and proposes a web search. y = search the web
     (sources shown as "web: <url>"), n = honest refusal.
  6. The durability demo: at that proposal type `exit`. The pause is saved
     in SQLite. Relaunch with --thread <id> (or --last): the pending
     proposal comes back; answer it and the same run completes.
"""

from dotenv import load_dotenv

load_dotenv()  # must run before graph imports so LangSmith env vars apply

import argparse
import sqlite3
import sys
import uuid

import openai
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.config import settings
from app.graph.build import build_graph
from app.graph.nodes.web_search import WEB_SOURCE_PREFIX, make_tavily_searcher
from app.rag.ingest import AutoSync, EmbeddingModelMismatchError, summarize
from app.rag.retriever import QdrantConnectionError, get_qdrant_client, get_retriever


class LeftPending(Exception):
    """The user chose to leave a web-search proposal unanswered and quit."""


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


def thread_config(thread_id: str) -> dict:
    # Every invoke/stream on a checkpointed graph must say WHICH thread.
    return {"configurable": {"thread_id": thread_id}}


def new_thread_id() -> str:
    return uuid.uuid4().hex[:8]


def latest_thread_id(checkpointer: SqliteSaver) -> str | None:
    """Most recently used thread (checkpoint ids are time-ordered)."""
    latest = next(iter(checkpointer.list(None, limit=1)), None)
    return latest.config["configurable"]["thread_id"] if latest else None


def announce(graph, thread_id: str) -> None:
    messages = graph.get_state(thread_config(thread_id)).values.get("messages", [])
    exchanges = sum(m.type == "human" for m in messages)
    if exchanges:
        print(f"[memory] resumed thread {thread_id} ({exchanges} earlier questions)")
    else:
        print(f"[memory] new thread {thread_id}")


def run_graph(graph, graph_input, config: dict, question: str = "") -> tuple[dict, dict | None]:
    """Stream one run (a new question, or a Command resuming a pause),
    printing each node as it runs. Returns (final state, interrupt payload
    if the run paused at the web-search gate, else None)."""
    final, retrieved, pending = {}, 0, None
    for mode, chunk in graph.stream(graph_input, config=config, stream_mode=["updates", "values"]):
        if mode == "values":
            final = chunk
            continue
        for node, update in chunk.items():
            if node == "__interrupt__":
                pending = update[0].value
            elif node == "contextualize_question":
                if update["clarification"]:
                    print("  [contextualize]   unclear — asking back instead of searching")
                elif update["question"] != question:
                    print(f'  [contextualize]   follow-up -> "{update["question"]}"')
            elif node == "retrieve":
                retrieved = len(update["documents"])
                print(f'  [retrieve]        "{update["search_query"]}" -> {chunks(retrieved)}')
            elif node == "grade_documents":
                print(f"  [grade_documents] {len(update['documents'])}/{retrieved} relevant")
            elif node == "transform_query":
                print(
                    f"  [transform_query] retry {update['retrieval_retries']}/"
                    f'{settings.max_retrieval_retries} -> "{update["search_query"]}"'
                )
            elif node == "propose_web_search":
                decision = "approved" if update["web_search_approved"] else "declined"
                print(f"  [web gate]        {decision}")
            elif node == "web_search":
                found = len(update["documents"])
                print(f"  [web_search]      {found} web result{'' if found == 1 else 's'}")
            elif node == "generate" and "generation_retries" in update:
                print(
                    f"  [generate]        regenerating with the critique "
                    f"({update['generation_retries']}/{settings.max_generation_retries})"
                )
            elif node == "reflect":
                if update["answer_critique"]:
                    print(f"  [reflect]         NOT grounded: {update['answer_critique']}")
                else:
                    print("  [reflect]         grounded")
            else:
                print(f"  [{node}]")
    return final, pending


def ask_human(proposal: dict) -> bool:
    """The human side of interrupt(): True/False to resume with, or
    LeftPending to quit and leave the pause saved in SQLite."""
    print(f"\n  [web gate] ⏸ {proposal['proposal']}")
    while True:
        try:
            answer = input("  Search the web? [y/N, or 'exit' to decide later] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            raise LeftPending from None
        if answer in {"exit", "quit"}:
            raise LeftPending
        if answer in {"y", "yes"}:
            return True
        if answer in {"", "n", "no"}:
            return False
        print("  Please answer y or n (or 'exit').")


def complete(graph, config: dict, result: dict, pending: dict | None, question: str = "") -> dict:
    """Answer web-search proposals until the run finishes. Each answer is
    sent as Command(resume=...) on the same thread — the gate node re-runs
    and interrupt() returns the answer instead of pausing."""
    while pending is not None:
        approved = ask_human(pending)
        result, pending = run_graph(graph, Command(resume=approved), config, question)
    return result


def report(result: dict, question: str) -> None:
    print(f"\nGraph: {result['messages'][-1].content}")
    if result["clarification"]:
        print("  (asked for clarification — nothing searched)")
        return
    details = [f"retries: {result['retrieval_retries']}"]
    sources = sorted({doc.metadata.get("source", "?") for doc in result["documents"]})
    from_web = any(source.startswith(WEB_SOURCE_PREFIX) for source in sources)
    if from_web:
        # The web search used the approved question, not the last doc rewrite.
        details.append(f'web search: "{result["question"]}"')
    elif result["search_query"] != question:
        details.append(f'searched: "{result["search_query"]}"')
    if sources:
        label = "web result" if from_web else "relevant chunk"
        count = chunks(len(result["documents"])).replace(" chunk", f" {label}")
        details.append(f"{count} from: {', '.join(sources)}")
        regenerations = result["generation_retries"]
        if result["answer_critique"]:
            details.append(f"UNVERIFIED: still not grounded after {regenerations} regeneration(s)")
        elif regenerations:
            details.append(f"grounded after {regenerations} regeneration(s)")
        else:
            details.append("grounded")
    else:
        details.append("no relevant chunks found")
    print(f"  ({'; '.join(details)})")


def resume_pending(graph, thread_id: str) -> None:
    """The durability demo: a thread left paused at the gate (even by a
    process that has since exited) shows its proposal again, and answering
    it completes the ORIGINAL run."""
    config = thread_config(thread_id)
    snapshot = graph.get_state(config)
    if not snapshot.next:
        return
    proposal = snapshot.interrupts[0].value
    print(f'[memory] this conversation is paused at the web-search gate for: "{proposal["question"]}"')
    result = complete(graph, config, {}, proposal, proposal["question"])
    report(result, proposal["question"])


def chat(conn: sqlite3.Connection, args: argparse.Namespace) -> None:
    checkpointer = SqliteSaver(conn)
    searcher = None
    if settings.tavily_api_key:
        searcher = make_tavily_searcher(settings.tavily_api_key, settings.web_search_max_results)
    try:
        # One client for both sync (writes) and retrieval (reads) — embedded
        # mode locks its folder to a single client, and sharing it means
        # deletions are visible to the next question immediately.
        client = get_qdrant_client()
        sync = AutoSync(client)
        print(f"[sync] {summarize(sync())}")
        graph = build_graph(
            retriever=get_retriever(client), checkpointer=checkpointer, searcher=searcher
        )
    except (QdrantConnectionError, EmbeddingModelMismatchError) as exc:
        sys.exit(f"[rag] {exc}")
    except openai.OpenAIError as exc:  # missing/invalid key fails here, at startup
        sys.exit(f"[openai] {type(exc).__name__}: {exc}\n{error_hint(exc) or 'Check OPENAI_API_KEY in .env.'}")
    if searcher is None:
        print("[web] TAVILY_API_KEY not set — web-search fallback off (retrieval cap ends in a refusal)")

    thread_id = args.thread or (args.last and latest_thread_id(checkpointer))
    if args.last and not thread_id:
        print("[memory] no saved conversations yet — starting a new one")
    thread_id = thread_id or new_thread_id()

    print("VoiceGraph — Stage 4: agentic RAG with memory, reflection and a human web-search gate "
          "('/new' = fresh conversation, 'exit' to quit)")
    announce(graph, thread_id)
    try:
        resume_pending(graph, thread_id)
        while True:
            try:
                question = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in {"exit", "quit", ""}:
                break
            if question == "/new":
                thread_id = new_thread_id()
                announce(graph, thread_id)
                continue
            config = thread_config(thread_id)
            try:
                stats = sync()
                if stats and (stats["added"] or stats["removed"]):
                    print(f"[sync] data/ changed — {summarize(stats)}")
                result, pending = run_graph(
                    graph, {"messages": [HumanMessage(content=question)]}, config, question
                )
                result = complete(graph, config, result, pending, question)
            except LeftPending:
                raise
            except Exception as exc:  # noqa: BLE001 — CLI guardrail
                print(f"\n[error] {type(exc).__name__}: {exc}")
                if hint := error_hint(exc):
                    print(hint)
                continue
            report(result, question)
    except LeftPending:
        print("\n[memory] left the web-search proposal pending — it's saved in the checkpoint.")

    print(f"\n[memory] resume with: uv run python backend/scripts/chat.py --thread {thread_id}  (or --last)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with VoiceGraph")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--thread", help="resume the conversation with this thread id")
    resume.add_argument("--last", action="store_true", help="resume the most recent conversation")
    args = parser.parse_args()

    # One long-lived connection for the whole session. (SqliteSaver's
    # from_conn_string() is a context manager — awkward for a REPL.)
    # check_same_thread=False is safe: the saver guards the connection with a
    # lock, and graph steps may run on worker threads.
    conn = sqlite3.connect(settings.checkpoint_db, check_same_thread=False)
    try:
        chat(conn, args)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
