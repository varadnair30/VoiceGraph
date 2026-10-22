"""Stage 1 node: retrieve — pull top-k chunks for the current search query.

The query is `state["search_query"]`: the standalone question on the first
pass (set by `contextualize_question`), a rewrite from `transform_query` on
later passes of the Stage 2 loop. It's echoed back into state so the trace
shows exactly what was searched on every pass. Retrieved Documents REPLACE
state["documents"] for `grade_documents` to filter.
"""

from app.graph.state import AgentState

RETRIEVED_FOR = "retrieved_for"  # metadata key: the parts of a compound question that found the chunk


def make_retrieve_node(retriever):
    def retrieve(state: AgentState) -> dict:
        query = state["search_query"]
        parts = state.get("sub_questions") or []
        prefetched = state.get("prefetched")
        if prefetched and not parts and state.get("retrieval_retries", 0) == 0 and prefetched["question"] == query:
            # Stage 8: already searched (and graded) while the rewrite ran.
            return {"documents": [g["document"] for g in prefetched["graded"]], "search_query": query}
        if parts and state.get("retrieval_retries", 0) == 0:
            # Stage 6: a compound question, one search per part. Live, "what if
            # I fail the assessment, and what if I don't accept the offer?" as ONE
            # query found 1 relevant chunk in 3 searches, and the answer said the
            # letter didn't cover the second part — it did.
            # Each chunk is tagged with EVERY part that found it: grade_documents
            # keeps it if it's relevant to any of them (a chunk answering only
            # the second part is not "relevant to" the whole two-part question —
            # live, the acceptance clause was rejected exactly that way).
            # Every part, not the first: the eval set caught the probation
            # clause found by both parts, tagged only with "sick leave?", and
            # rejected against it.
            found: dict[tuple, tuple] = {}  # key -> (document, parts that found it)
            for part in parts:
                for document in retriever.invoke(part):
                    key = (document.metadata.get("source"), document.page_content)
                    found.setdefault(key, (document, []))[1].append(part)
            documents = [
                document.model_copy(update={"metadata": {**document.metadata, RETRIEVED_FOR: found_by}})
                for document, found_by in found.values()
            ]
            return {"documents": documents, "search_query": query, "sub_questions": parts}
        documents = retriever.invoke(query)
        return {"documents": documents, "search_query": query}

    return retrieve
