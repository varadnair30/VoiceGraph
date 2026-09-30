"""Stage 3b — terminal chat over the agentic RAG graph: memory + answer reflection.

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
  5. Stage 2 is unchanged: vague wording -> rewrite cycle; off-topic ->
     capped, honest refusal. All of it visible in the LangSmith trace too.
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


def run_turn(graph, question: str, config: dict) -> dict:
    """Stream one question through the graph, printing each node as it runs.
    Returns the final state."""
    final, retrieved = {}, 0
    for mode, chunk in graph.stream(
        {"messages": [HumanMessage(content=question)]},
        config=config,
        stream_mode=["updates", "values"],
    ):
        if mode == "values":
            final = chunk
            continue
        for node, update in chunk.items():
            if node == "contextualize_question":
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
    return final


def chat(conn: sqlite3.Connection, args: argparse.Namespace) -> None:
    checkpointer = SqliteSaver(conn)
    try:
        # One client for both sync (writes) and retrieval (reads) — embedded
        # mode locks its folder to a single client, and sharing it means
        # deletions are visible to the next question immediately.
        client = get_qdrant_client()
        sync = AutoSync(client)
        print(f"[sync] {summarize(sync())}")
        graph = build_graph(retriever=get_retriever(client), checkpointer=checkpointer)
    except (QdrantConnectionError, EmbeddingModelMismatchError) as exc:
        sys.exit(f"[rag] {exc}")
    except openai.OpenAIError as exc:  # missing/invalid key fails here, at startup
        sys.exit(f"[openai] {type(exc).__name__}: {exc}\n{error_hint(exc) or 'Check OPENAI_API_KEY in .env.'}")

    thread_id = args.thread or (args.last and latest_thread_id(checkpointer))
    if args.last and not thread_id:
        print("[memory] no saved conversations yet — starting a new one")
    thread_id = thread_id or new_thread_id()

    print("VoiceGraph — Stage 3b: agentic RAG with memory, clarify gate and answer reflection ('/new' = fresh conversation, 'exit' to quit)")
    announce(graph, thread_id)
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
        try:
            stats = sync()
            if stats and (stats["added"] or stats["removed"]):
                print(f"[sync] data/ changed — {summarize(stats)}")
            result = run_turn(graph, question, thread_config(thread_id))
        except Exception as exc:  # noqa: BLE001 — CLI guardrail
            print(f"\n[error] {type(exc).__name__}: {exc}")
            if hint := error_hint(exc):
                print(hint)
            continue
        print(f"\nGraph: {result['messages'][-1].content}")
        if result["clarification"]:
            print("  (asked for clarification — nothing searched)")
            continue
        details = [f"retries: {result['retrieval_retries']}"]
        if result["search_query"] != question:
            details.append(f'searched: "{result["search_query"]}"')
        sources = sorted({doc.metadata.get("source", "?") for doc in result["documents"]})
        if sources:
            relevant = chunks(len(result["documents"])).replace(" chunk", " relevant chunk")
            details.append(f"{relevant} from: {', '.join(sources)}")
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
