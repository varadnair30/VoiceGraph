"""Stage 1 node: retrieve — pull top-k chunks for the latest user question.

The query is the most recent human message in state. Retrieved Documents
land in state["documents"] for downstream nodes (generate now; the
grade_documents critic in Stage 2).
"""

from app.graph.state import AgentState


def make_retrieve_node(retriever):
    def retrieve(state: AgentState) -> dict:
        question = state["messages"][-1].content
        documents = retriever.invoke(question)
        return {"documents": documents}

    return retrieve
