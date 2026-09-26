"""Stage 1 node: retrieve — pull top-k chunks for the current search query.

The query is `state["search_query"]`: the standalone question on the first
pass (set by `contextualize_question`), a rewrite from `transform_query` on
later passes of the Stage 2 loop. It's echoed back into state so the trace
shows exactly what was searched on every pass. Retrieved Documents REPLACE
state["documents"] for `grade_documents` to filter.
"""

from app.graph.state import AgentState


def make_retrieve_node(retriever):
    def retrieve(state: AgentState) -> dict:
        query = state["search_query"]
        documents = retriever.invoke(query)
        return {"documents": documents, "search_query": query}

    return retrieve
