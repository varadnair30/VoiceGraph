"""Stage 4 node: web_search — fetch web results after a human approved it.

Runs only after `propose_web_search` got an explicit yes. It searches the
STANDALONE QUESTION — the exact text the user saw in the proposal — not the
last retrieval rewrite: those rewrites are steered toward the local corpus's
vocabulary (CORPUS_DESCRIPTION), which is the wrong target for the web (live:
"capital of Australia?" had been rewritten to "geographical center of
Australian governance"), and searching something other than what was
approved would break the consent the gate exists for.

Results become ordinary `Document`s with `source = "web: <url>"`, so
generate cites them like local chunks and the provenance is audible, and
`reflect` still checks the answer is grounded in them. Web results are NOT
sent back through grade_documents: that would re-enter the retrieval cycle,
whose cap is already spent. The groundedness check downstream is the net.

`searcher` is injectable: any `query -> list[Document]`. Production wiring
(`make_tavily_searcher`) needs TAVILY_API_KEY; tests pass a fake.
"""

from typing import Callable

from langchain_core.documents import Document
from langchain_core.tools import ToolException
from langchain_tavily import TavilySearch

from app.graph.state import AgentState

Searcher = Callable[[str], list[Document]]

WEB_SOURCE_PREFIX = "web: "


def is_web_source(document: Document) -> bool:
    return document.metadata.get("source", "").startswith(WEB_SOURCE_PREFIX)


def tavily_results_to_documents(raw: dict) -> list[Document]:
    """Tavily's {"results": [{url, title, content, ...}]} -> citable Documents."""
    return [
        Document(
            page_content=result["content"],
            metadata={"source": WEB_SOURCE_PREFIX + result["url"], "title": result.get("title", "")},
        )
        for result in raw.get("results", [])
        if result.get("content") and result.get("url")
    ]


def make_tavily_searcher(api_key: str, max_results: int) -> Searcher:
    tool = TavilySearch(tavily_api_key=api_key, max_results=max_results)

    def search(query: str) -> list[Document]:
        try:
            raw = tool.invoke({"query": query})
        except ToolException:
            # TavilySearch RAISES when a search finds nothing. No results is an
            # answer, not a crash: generate then refuses honestly.
            return []
        return tavily_results_to_documents(raw)

    return search


def make_web_search_node(searcher: Searcher):
    def web_search(state: AgentState) -> dict:
        # The user's own relevant chunks (when they asked for the web AND their
        # documents had something) stay, ahead of the web results.
        local = [doc for doc in state.get("documents", []) if not is_web_source(doc)]
        return {"documents": local + searcher(state["question"])}

    return web_search
