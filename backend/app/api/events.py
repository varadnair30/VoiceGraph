"""Turn telemetry — graph stream chunks -> client events, shared by the API and chat.py.

One `TurnTelemetry` per run (a new question, or a resume of a paused one).
Feed it every (mode, chunk) from `graph.stream`/`graph.astream` with
stream_mode=["updates", "messages", "values"] ("messages" is optional: the
terminal client doesn't stream tokens) and send/print what it returns:

  {"type": "thread", "thread_id"}      first event of every API stream
  {"type": "node", "node", ...}        one per node run, with node-specific details
  {"type": "token", "text"}            answer text as it's generated — `generate` ONLY
  {"type": "answer_retracted", ...}    the streamed answer was rejected; a correction follows
  {"type": "unverified", ...}          rejected at the regeneration cap; the answer STANDS
  {"type": "interrupt", "proposal"}    paused at the web-search gate; the stream ends here
  {"type": "final", ...}               the authoritative answer (see `final_event`)
  {"type": "error", "error", "message"}

Token filtering: grade_documents, contextualize_question, transform_query
and reflect also call LLMs — structured-output JSON and query rewrites. In
"messages" mode every token carries the node that produced it
(metadata["langgraph_node"]); only `generate` tokens ever reach a client.

Retraction vs. unverified — two different promises to the listener:
  - answer_retracted: "wait — a correction is coming". Emitted when reflect
    rejected the answer AND a regeneration actually starts (its first token,
    or generate's update if the model doesn't stream). Tokens of the
    regeneration arrive BEFORE generate's update, so waiting for the update
    would put corrected text ahead of the retraction.
  - unverified: "this answer stands, but the critic didn't accept it" —
    emitted when the run ends with a rejection and no regeneration (the
    regeneration cap was hit). `final.grounded` is then False.
  The formatter never re-implements the router's cap logic: a rejection is
  held as pending and resolved by what the graph actually did next.

Why retraction is a TEXT-client luxury: a web UI can swap streamed text in
place, but spoken audio can't be unsaid. Stage 6 must choose, with real
latency numbers (see `timings` in `final`), between buffer-then-speak (wait
for reflect, mask the critic's latency with filler audio — the current lean)
and a human-style spoken correction ("actually, let me rephrase that...").
A correctness-first client can ignore `token` events and render `final` only.

Timings: LangGraph emits a node's update when the node FINISHES and the
graph runs one node at a time, so a node's duration is the gap since the
previous update (slightly over-counting LangGraph's own overhead). Nodes
that run several times (retrieve on the retry path) report total seconds and
a count. A resumed run times only itself — the human's thinking time at the
gate is never in any number.
"""

import time

from langchain_core.documents import Document

from app.graph.nodes.web_search import is_web_source


def grounded_verdict(values: dict) -> bool | None:
    """True/False when reflect checked the answer; None when nothing was
    checked (clarify turns, refusals — generate skips reflect without documents)."""
    if values.get("clarification") or not values.get("documents"):
        return None
    return not values.get("answer_critique")


def summarize_state(values: dict) -> dict:
    """The answer-level summary of a finished turn, from graph state alone —
    used by `final` events and by GET /threads/{id} ("last")."""
    documents: list[Document] = values.get("documents", [])
    ai_messages = [m for m in values.get("messages", []) if m.type == "ai"]
    return {
        "answer": ai_messages[-1].content if ai_messages else "",
        "question": values.get("question", ""),
        "clarification": bool(values.get("clarification")),
        "search_query": values.get("search_query", ""),
        "retrieval_retries": values.get("retrieval_retries", 0),
        "generation_retries": values.get("generation_retries", 0),
        "sources": sorted({doc.metadata.get("source", "?") for doc in documents}),
        "chunks": len(documents),
        "from_web": any(is_web_source(doc) for doc in documents),
        "grounded": grounded_verdict(values),
        "critique": values.get("answer_critique", ""),
    }


class TurnTelemetry:
    def __init__(self, typed_question: str = ""):
        self.typed_question = typed_question
        self.values: dict = {}
        self.interrupted = False
        self._retrieved = 0
        self._pending_rejection: str | None = None
        self._start = time.perf_counter()
        self._last_mark = self._start
        self._first_token_at: float | None = None
        self._timings: dict[str, float] = {}
        self._runs: dict[str, int] = {}

    def feed(self, mode: str, chunk) -> list[dict]:
        if mode == "values":
            self.values = chunk
            return []
        if mode == "messages":
            return self._on_message(*chunk)
        events: list[dict] = []
        for node, update in chunk.items():
            events += self._on_update(node, update)
        return events

    def _on_message(self, message, metadata: dict) -> list[dict]:
        if metadata.get("langgraph_node") != "generate" or not message.content:
            return []
        events = self._resolve_rejection(regenerating=True)
        if self._first_token_at is None:
            self._first_token_at = time.perf_counter()
        events.append({"type": "token", "text": message.content})
        return events

    def _on_update(self, node: str, update) -> list[dict]:
        if node == "__interrupt__":
            self.interrupted = True
            return [{"type": "interrupt", "proposal": update[0].value, **self._timing_fields()}]
        now = time.perf_counter()
        self._timings[node] = self._timings.get(node, 0.0) + (now - self._last_mark)
        self._runs[node] = self._runs.get(node, 0) + 1
        self._last_mark = now

        events: list[dict] = []
        detail: dict = {}
        if node == "contextualize_question":
            detail = {
                "question": update["question"],
                "clarify": bool(update["clarification"]) and not update.get("small_talk", False),
                "small_talk": update.get("small_talk", False),
                "web_requested": update.get("web_search_approved", False),
                "rewritten": update["question"] != self.typed_question,
            }
        elif node == "retrieve":
            self._retrieved = len(update["documents"])
            detail = {"query": update["search_query"], "chunks": self._retrieved}
            if update.get("sub_questions"):
                detail["parts"] = update["sub_questions"]  # searched one by one
        elif node == "grade_documents":
            detail = {"relevant": len(update["documents"]), "of": self._retrieved}
        elif node == "transform_query":
            detail = {"retry": update["retrieval_retries"], "query": update["search_query"]}
        elif node == "propose_web_search":
            detail = {"approved": update["web_search_approved"]}
        elif node == "web_search":
            detail = {"results": len(update["documents"]), "query": update.get("web_query", "")}
        elif node == "generate":
            regeneration = update.get("generation_retries", 0)
            if regeneration:
                events += self._resolve_rejection(regenerating=True)
            detail = {"regeneration": regeneration}
        elif node == "reflect":
            critique = update["answer_critique"]
            detail = {"grounded": not critique, "critique": critique}
            if critique:
                self._pending_rejection = critique
        events.append({"type": "node", "node": node, **detail})
        return events

    def _resolve_rejection(self, *, regenerating: bool) -> list[dict]:
        if self._pending_rejection is None:
            return []
        critique, self._pending_rejection = self._pending_rejection, None
        if regenerating:
            return [{"type": "answer_retracted", "critique": critique}]
        return [{"type": "unverified", "critique": critique}]

    def _timing_fields(self) -> dict:
        ttft = self._first_token_at - self._start if self._first_token_at else None
        return {
            "timings": {
                node: {"seconds": round(seconds, 3), "runs": self._runs[node]}
                for node, seconds in self._timings.items()
            },
            "time_to_first_token": round(ttft, 3) if ttft is not None else None,
        }

    def finish(self) -> list[dict]:
        """Call when the stream ends. Paused runs get no `final` — their
        `interrupt` event already went out."""
        if self.interrupted:
            return []
        events = self._resolve_rejection(regenerating=False)
        events.append({"type": "final", **summarize_state(self.values), **self._timing_fields()})
        return events
