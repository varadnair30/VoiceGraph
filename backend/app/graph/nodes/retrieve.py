"""Stage 1 node: retrieve — pull top-k chunks for the current search query.

Stage 2: the query is `state["search_query"]` when set (a rewrite from
`transform_query`), else the most recent human message. The resolved query
is written back into state, so the trace shows exactly what was searched on
every pass of the loop. Retrieved Documents land in state["documents"] for
`grade_documents` to filter.
"""

from app.graph.state import AgentState


def make_retrieve_node(retriever):
    def retrieve(state: AgentState) -> dict:
        query = state.get("search_query") or state["messages"][-1].content
        documents = retriever.invoke(query)
        return {"documents": documents, "search_query": query}

    return retrieve
