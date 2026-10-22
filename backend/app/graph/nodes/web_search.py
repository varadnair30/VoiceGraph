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

Stage 8 — the web QUERY. Live, "what is NWT's dress code policy?" found a
school called NWT: the question names the organisation the way the user
says it, not the way their documents do. A rule in the rewrite prompt changed
nothing (6/9 either way), so a small focused step writes the query from the
question + the user's document names and descriptions: the organisation in
full ("NWT Inc. software company") and NEVER people's names, contact details
or IDs — the query leaves the machine. Probe: 7/7, twice. A code scrub drops
emails, phone numbers and long IDs whatever the model writes. Same question,
more precise wording — the consent stands, and the query is shown in the
trace ("Searched the web for …"). Any failure falls back to the question.
"""

import re
from typing import Callable

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import ToolException
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

from app.graph.state import AgentState

Searcher = Callable[[str], list[Document]]
# question -> what to type into the web search
WebQueryWriter = Callable[[str], str]

WEB_QUERY_PROMPT = (
    "You write the query for a PUBLIC web search engine, for a question a user asked about their own "
    "documents' world. Rules:\n"
    "1. Keep the question's meaning. Keep it short (under 15 words), in natural language.\n"
    "2. If the question mentions an organisation, product or place that the user's documents name more "
    "fully, use the fuller form and say what kind of thing it is, so the search finds the right one "
    "(e.g. 'NWT' with a document 'NWT_Inc_Offer_Letter.pdf' about a software engineer job -> 'NWT Inc. "
    "software company').\n"
    "3. NEVER include people's names, email addresses, phone numbers, employee or reference IDs — the "
    "query leaves the user's machine. Use the documents only to identify organisations.\n"
    "4. If the question doesn't depend on the documents at all, keep it as it is."
)
# Belt and braces for rule 3: whatever the model writes, these never leave.
_PRIVATE = re.compile(
    r"\S+@\S+\.\S+"  # emails
    r"|\+?\d[\d\s\-()]{8,}\d"  # phone numbers
    r"|\b(?=[A-Za-z/\-]*\d)[A-Za-z0-9/\-]*\d{6,}[A-Za-z0-9/\-]*\b",  # long reference IDs (AB12345678901)
)


class WebQuery(BaseModel):
    query: str = Field(description="The web search query")


def scrub(query: str) -> str:
    return " ".join(_PRIVATE.sub(" ", query).split())


def make_llm_web_query(
    model: BaseChatModel, document_names: Callable[[], list[str]], corpus_description: Callable[[], str]
) -> WebQueryWriter:
    def write(question: str) -> str:
        try:
            structured = model.with_structured_output(WebQuery)
            written = structured.invoke([
                SystemMessage(content=WEB_QUERY_PROMPT),
                HumanMessage(content=(
                    f"The user's documents: {', '.join(document_names()) or '(none)'}\n"
                    f"What they're about: {corpus_description()}\n\nQuestion: {question}"
                )),
            ]).query
        except Exception:  # noqa: BLE001 — a failed rewrite must not cost the search
            written = ""
        return scrub(written) or scrub(question) or question

    return write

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


def make_web_search_node(searcher: Searcher, query_writer: WebQueryWriter | None = None):
    def web_search(state: AgentState) -> dict:
        # The user's own relevant chunks (when they asked for the web AND their
        # documents had something) stay, ahead of the web results.
        local = [doc for doc in state.get("documents", []) if not is_web_source(doc)]
        query = query_writer(state["question"]) if query_writer else state["question"]
        return {"documents": local + searcher(query), "web_query": query}

    return web_search
