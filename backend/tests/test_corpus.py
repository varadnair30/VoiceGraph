"""Stage 5b tests — corpus descriptions, offline.

The describer and condenser are fakes that record their calls, so tests
assert WHEN the LLM would be called (once per file version / user edit),
not just what gets stored.
"""

from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from app.graph.build import build_graph
from app.graph.nodes.contextualize_question import Contextualized
from app.graph.nodes.reflect import Reflection
from app.rag.corpus import GENERIC_DESCRIPTION, CorpusStore, DocumentDescription, document_sample
from app.rag.parsers import ParsedFile, ParsedPage


def parsed(name, text, digest="v1", pages=None):
    pages = pages or [ParsedPage(1, text, "text", "full")]
    return ParsedFile(name, pages, digest=digest)


class FakeDescriber:
    """Describes from the first sentence of the sample; a user description
    mentioning "HR" on a non-HR document is a mismatch."""

    def __init__(self):
        self.calls = []

    def __call__(self, name, sample, user_description):
        self.calls.append((name, user_description))
        topics = sample.split(".")[0]
        fits = None
        if user_description:
            fits = not ("HR" in user_description and "HR" not in sample)
        description = f"{user_description}: {topics}" if fits else topics
        note = "" if fits is not False else f"looks like: {topics}"
        return DocumentDescription(
            content_topics=topics, user_description_fits=fits, note=note, description=description
        )


def store(tmp_path, describer=None, **kwargs):
    describer = describer or FakeDescriber()
    corpus = CorpusStore(tmp_path / "corpus.json", describer, override="", **kwargs)
    return corpus, describer


def test_each_document_is_described_once_per_version(tmp_path):
    corpus, describer = store(tmp_path)
    files = [parsed("deck.pptx", "Q3 sales targets by region."), parsed("hr.pdf", "HR leave rules.")]

    corpus.refresh(files)
    corpus.refresh(files)  # nothing changed: no LLM calls
    corpus.refresh([parsed("deck.pptx", "Q4 sales targets.", digest="v2"), files[1]])

    assert describer.calls == [("deck.pptx", None), ("hr.pdf", None), ("deck.pptx", None)]
    assert corpus.current() == "deck.pptx: Q4 sales targets; hr.pdf: HR leave rules"


def test_the_users_description_is_kept_and_a_change_re_reconciles(tmp_path):
    corpus, describer = store(tmp_path)
    file = parsed("handbook.docx", "Leave rules for staff.")
    corpus.refresh([file])
    corpus.set_user_description("handbook.docx", "Rules for employees in India")
    corpus.refresh([file])  # same file version, but the user's text changed

    assert describer.calls[-1] == ("handbook.docx", "Rules for employees in India")
    assert corpus.current() == "handbook.docx: Rules for employees in India: Leave rules for staff"
    corpus.refresh([file])
    assert len(describer.calls) == 2  # reconciled once, not on every sync


def test_a_mismatching_description_is_flagged_not_used(tmp_path):
    corpus, _ = store(tmp_path)
    corpus.set_user_description("q3.pptx", "Company HR leave policy")
    warnings = corpus.refresh([parsed("q3.pptx", "Q3 regional sales targets.")])

    assert "doesn't match its content" in warnings[0] and "looks like: Q3 regional sales targets" in warnings[0]
    assert corpus.current() == "q3.pptx: Q3 regional sales targets"  # content-based
    entry = corpus.entries()["q3.pptx"]
    assert entry["fits"] is False and entry["user_description"] == "Company HR leave policy"


def test_deleted_files_drop_out(tmp_path):
    corpus, _ = store(tmp_path)
    corpus.refresh([parsed("a.pdf", "Alpha."), parsed("b.pdf", "Beta.")])
    corpus.refresh([parsed("a.pdf", "Alpha.")])

    assert set(corpus.entries()) == {"a.pdf"}
    assert corpus.current() == "a.pdf: Alpha"


def test_a_document_with_no_text_yet_uses_the_users_words_unverified(tmp_path):
    corpus, describer = store(tmp_path)
    corpus.set_user_description("scan.pdf", "Warranty card")
    deferred = ParsedFile("scan.pdf", [ParsedPage(1, "", "none", "deferred")], digest="v1")
    corpus.refresh([deferred])

    entry = corpus.entries()["scan.pdf"]
    assert describer.calls == []  # nothing to read, no LLM call
    assert entry["description"] == "Warranty card" and "not checked" in entry["note"]


def test_long_collections_are_condensed_once(tmp_path):
    condensed = []

    def condenser(lines, max_chars):
        condensed.append(lines)
        return "many sales and HR documents"

    corpus, _ = store(tmp_path, condenser=condenser, max_chars=100)
    files = [parsed(f"doc{i}.pdf", f"Topic number {i} with a fairly long description.") for i in range(5)]
    corpus.refresh(files)
    corpus.refresh(files)

    assert corpus.current() == "many sales and HR documents"
    assert len(condensed) == 1  # cached until the set of descriptions changes


def test_no_documents_means_a_generic_description(tmp_path):
    corpus, _ = store(tmp_path)
    assert corpus.current() == GENERIC_DESCRIPTION
    corpus.refresh([])
    assert corpus.current() == GENERIC_DESCRIPTION


def test_an_env_override_wins(tmp_path):
    corpus = CorpusStore(tmp_path / "corpus.json", FakeDescriber(), override="LangGraph docs")
    corpus.refresh([parsed("a.pdf", "Alpha.")])
    assert corpus.current() == "LangGraph docs"


def test_a_reader_sees_another_stores_writes(tmp_path):
    """The graph's provider and AutoSync's store are separate objects on the
    same file (different threads in the API server)."""
    writer, _ = store(tmp_path)
    reader = CorpusStore(tmp_path / "corpus.json", override="")
    assert reader.current() == GENERIC_DESCRIPTION
    writer.refresh([parsed("a.pdf", "Alpha.")])
    assert reader.current() == "a.pdf: Alpha"


def test_the_sample_is_the_opening_plus_later_headings():
    pages = [ParsedPage(1, "Intro " * 500, "text", "full"), ParsedPage(2, "Pricing\nBasic 10", "text", "full")]
    sample = document_sample(ParsedFile("x.pdf", pages), limit=1000)

    assert len(sample) <= 1000
    assert sample.startswith("Intro") and sample.endswith("Later sections: Pricing")


class RecordingChatModel(GenericFakeChatModel):
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_the_rewriter_reads_the_description_at_runtime(tmp_path):
    """No rebuild: a description that changes between two questions changes
    the rewriter's prompt for the second one."""
    current = {"text": "LangGraph docs"}
    rewriter = RecordingChatModel(messages=iter([AIMessage(content="rewrite")] * 6))
    graph = build_graph(
        model=GenericFakeChatModel(messages=iter([AIMessage(content="answer")] * 4)),
        grader_model=rewriter,
        retriever=SimpleNamespace(invoke=lambda query: []),
        grader=lambda question, query, doc: False,
        contextualizer=lambda question, history: Contextualized(next_step="search", question=question),
        critic=lambda question, documents, answer: Reflection(critique="", grounded=True),
        max_retrieval_retries=1,
        checkpointer=InMemorySaver(),
        corpus_description=lambda: current["text"],
    )
    config = {"configurable": {"thread_id": "t"}}
    graph.invoke({"messages": [HumanMessage(content="q1")]}, config)
    current["text"] = "Company handbook: leave, payroll"
    graph.invoke({"messages": [HumanMessage(content="q2")]}, config)

    prompts = [call[0].content for call in rewriter.calls]
    assert "documents about: LangGraph docs." in prompts[0]
    assert "documents about: Company handbook: leave, payroll." in prompts[-1]
