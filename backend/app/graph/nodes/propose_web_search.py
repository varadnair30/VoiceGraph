"""Stage 4 node: propose_web_search — the human gate, a durable interrupt().

Reached when retrieval exhausted its retry cap: the documents don't answer
the question. Instead of refusing straight away, the graph proposes a web
search and PAUSES until a human decides. Searching the web is an action
with consequences (cost, and answers from outside the user's own documents),
so the model never takes it alone.

How interrupt() works — and why this node is deliberately "dumb":
  - `interrupt(payload)` stops the run and saves state to the checkpointer.
    The caller sees the payload (chat.py prints it; Stage 6 will speak it).
  - The run continues when the caller sends `Command(resume=<answer>)` on
    the same thread — possibly from a DIFFERENT PROCESS, hours later: the
    pause lives in the checkpoint, not in memory.
  - On resume this node RE-RUNS FROM ITS FIRST LINE, and interrupt() then
    returns the resume value instead of pausing. So everything before
    interrupt() executes twice. It must therefore be LLM-free and side-
    effect-free: the payload is built purely from state. (An LLM call here
    would run — and bill — twice.)
  - interrupt() needs a checkpointer; build_graph refuses to wire this node
    without one.

Consent must match action: the payload shows the exact query that will be
searched (the standalone question the user asked — not a corpus-flavoured
rewrite), and only an explicit True counts as approval. Anything else
(False, None, "no", a typo) is a rejection: the gate fails closed.

Stage 6: a question that ITSELF asked for the web ("can you search the web
for what happens if I decline?") arrives here already approved —
contextualize_question set `web_search_approved` from the user's own words,
and the rewrite dropped the request, so the query searched is the question
they asked. Asking "Should I search the web?" again would be a pointless
round trip, so the gate passes straight through. The documents were still
searched first (the user's choice: docs first, then web).
"""

from langgraph.types import interrupt

from app.graph.state import AgentState


def propose_web_search(state: AgentState) -> dict:
    if state.get("web_search_approved") is True:
        return {"web_search_approved": True}  # asked for in the question itself
    question = state["question"]
    attempts = state["retrieval_retries"] + 1
    searches = "search" if attempts == 1 else "searches"
    payload = {
        "question": question,
        "query": question,
        "attempts": attempts,
        "proposal": (
            f"I couldn't find that in your documents after {attempts} {searches}. "
            f'Should I search the web for "{question}"?'
        ),
    }
    approved = interrupt(payload)
    return {"web_search_approved": approved is True}
