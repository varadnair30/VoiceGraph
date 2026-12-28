"""Offline demo: run the REAL graph with fake LLMs, retriever and grader (no API key, no Qdrant).

Run from the repo root:

    uv run python backend/scripts/hello_offline.py

The graph, state schema, reducer, and invoke() path are 100% real — only the
models (GenericFakeChatModel), retriever (FakeRetriever) and grader are
swapped. This is the same dependency-injection trick the tests use, and it's
how you'll keep iterating when you don't want to burn API credits.
"""

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from app.graph.build import build_graph
from app.graph.nodes.reflect import Reflection
from app.graph.nodes.contextualize_question import Contextualized


class FakeRetriever:
    def invoke(self, query: str):
        return [
            Document(
                page_content="(offline demo chunk) VoiceGraph retrieves before it answers.",
                metadata={"source": "demo.md"},
            )
        ]


def main() -> None:
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="I'm VoiceGraph running offline — the graph is real, "
                    "only my brain is fake [1]. Add OPENAI_API_KEY to .env and run "
                    "backend/scripts/chat.py for the real thing."
                )
            ]
        )
    )
    graph = build_graph(
        model=fake_model,
        grader_model=GenericFakeChatModel(messages=iter([])),  # never called: no rewrites
        retriever=FakeRetriever(),
        grader=lambda question, query, doc: True,  # every chunk relevant -> no retry loop
        contextualizer=lambda question, history: Contextualized(next_step="search", question=question),
        critic=lambda question, documents, answer: Reflection(critique="", grounded=True),
    )

    print(
        "Invoking graph: START -> contextualize_question -> retrieve -> "
        "grade_documents -> generate -> reflect -> END ...\n"
    )
    result = graph.invoke({"messages": [HumanMessage(content="Hello, VoiceGraph!")]})

    print("Final state came back from invoke(). Messages in state:")
    for msg in result["messages"]:
        print(f"  [{msg.type:>5}] {msg.content}")
    print(f"\nDocuments retrieved into state: {len(result['documents'])}")
    for doc in result["documents"]:
        print(f"  - ({doc.metadata['source']}) {doc.page_content}")


if __name__ == "__main__":
    main()
