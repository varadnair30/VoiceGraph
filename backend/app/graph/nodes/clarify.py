"""Stage 3 node: clarify — ask the user what they mean, instead of guessing.

Reached only when contextualize_question judged the question unclear
("what is it used for?" with nothing for "it" to refer to). The turn ends
here: no retrieval, no grading, no generated answer.

The clarifying question IS written to `messages` — it's a real assistant
turn. That's what makes multi-turn clarification free: the user's reply
("the checkpointer") arrives as a follow-up, and contextualize_question
resolves it against this question on the next turn.

`documents` is cleared because retrieve never runs on this path: without
it, the previous turn's chunks would still sit in state and be reported as
this turn's sources.
"""

from langchain_core.messages import AIMessage

from app.graph.state import AgentState


def clarify(state: AgentState) -> dict:
    return {"messages": [AIMessage(content=state["clarification"])], "documents": []}
