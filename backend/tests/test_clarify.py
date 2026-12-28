"""Clarity gate tests — ask back instead of guessing, fully offline.

A stub contextualizer plays the cheap model: it returns scripted verdicts
(clear + standalone question, or unclear + clarifying question) and records
every call, so tests can assert both routing and "no LLM call was made".
"""

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.build import build_graph
from app.graph.nodes.reflect import Reflection
from app.graph.nodes.contextualize_question import (
    Contextualized,
    contextualize_messages,
    asks_for_web,
    might_be_compound,
    might_be_vague,
)

DOCS = [
    Document(
        page_content="A checkpointer saves graph state after every step.",
        metadata={"source": "langgraph_basics.md"},
    )
]
ASK_BACK = "What does 'it' refer to?"


class FakeRetriever:
    def __init__(self):
        self.seen_queries: list[str] = []

    def invoke(self, query: str):
        self.seen_queries.append(query)
        return list(DOCS)


class ScriptedContextualizer:
    """Pops one scripted Contextualized per call; records (question, history)."""

    def __init__(self, *verdicts: Contextualized):
        self.verdicts = list(verdicts)
        self.calls: list[tuple[str, list[str]]] = []

    def __call__(self, question, history):
        self.calls.append((question, [m.content for m in history]))
        assert self.verdicts, f"unexpected contextualize call for {question!r}"
        return self.verdicts.pop(0)


def clear(question: str) -> Contextualized:
    return Contextualized(next_step="search", question=question)


def unclear(ask_back: str = ASK_BACK) -> Contextualized:
    return Contextualized(next_step="ask_back", clarifying_question=ask_back)


def make_graph(contextualizer, checkpointer=None):
    retriever = FakeRetriever()
    graph = build_graph(
        model=GenericFakeChatModel(
            messages=iter([AIMessage(content=f"answer {i}") for i in range(1, 10)])
        ),
        grader_model=GenericFakeChatModel(messages=iter([])),  # no rewrites expected
        retriever=retriever,
        grader=lambda question, query, doc: True,
        contextualizer=contextualizer,
        critic=lambda question, documents, answer: Reflection(critique="", grounded=True),
        checkpointer=checkpointer,
        speculative_search=False,  # these tests read the retriever's exact query log
    )
    return graph, retriever


def run(graph, question: str, thread_id: str | None = None) -> tuple[dict, list[str]]:
    config = {"configurable": {"thread_id": thread_id}} if thread_id else None
    path, final = [], None
    for mode, chunk in graph.stream(
        {"messages": [HumanMessage(content=question)]},
        config=config,
        stream_mode=["updates", "values"],
    ):
        if mode == "updates":
            path.extend(chunk)
        else:
            final = chunk
    return final, path


def test_vague_opener_is_answered_with_a_clarifying_question_and_no_retrieval():
    contextualizer = ScriptedContextualizer(unclear())
    graph, retriever = make_graph(contextualizer)
    final, path = run(graph, "what is it used for?")

    assert path == ["contextualize_question", "clarify"]
    assert retriever.seen_queries == []  # no chunk got to supply its own answer
    assert final["messages"][-1].content == ASK_BACK
    assert final["documents"] == []


def test_clear_opener_without_references_makes_no_contextualize_call():
    contextualizer = ScriptedContextualizer()  # any call would fail
    graph, retriever = make_graph(contextualizer)
    final, path = run(graph, "what is a checkpointer?")

    assert contextualizer.calls == []
    assert "clarify" not in path
    assert retriever.seen_queries == ["what is a checkpointer?"]


def test_a_flagged_but_clear_question_is_checked_and_passes_through():
    question = "what does this document say about notice?"  # "this" trips the filter
    contextualizer = ScriptedContextualizer(clear(question))
    graph, retriever = make_graph(contextualizer)
    final, path = run(graph, question)

    assert len(contextualizer.calls) == 1
    assert path[-2:] == ["generate", "reflect"]
    assert retriever.seen_queries == [question]


def test_ambiguous_follow_up_gets_a_clarifying_question():
    contextualizer = ScriptedContextualizer(unclear("Which other one do you mean?"))
    graph, retriever = make_graph(contextualizer, InMemorySaver())
    run(graph, "what is a checkpointer?", thread_id="t1")
    final, path = run(graph, "what about the other one?", thread_id="t1")

    assert path == ["contextualize_question", "clarify"]
    assert retriever.seen_queries == ["what is a checkpointer?"]  # turn 2 never searched
    assert final["messages"][-1].content == "Which other one do you mean?"


def test_reply_to_a_clarification_resolves_the_original_question():
    """The clarifying question is saved as a real assistant turn, so the
    user's answer is contextualized against it on the next turn."""
    contextualizer = ScriptedContextualizer(
        unclear(), clear("what is the checkpointer used for?")
    )
    graph, retriever = make_graph(contextualizer, InMemorySaver())
    run(graph, "what is it used for?", thread_id="t1")
    final, path = run(graph, "the checkpointer", thread_id="t1")

    question, history = contextualizer.calls[1]
    assert question == "the checkpointer"
    assert history == ["what is it used for?", ASK_BACK]
    assert retriever.seen_queries == ["what is the checkpointer used for?"]
    assert path[-2:] == ["generate", "reflect"]


def test_clarify_turn_does_not_report_the_previous_turns_documents():
    contextualizer = ScriptedContextualizer(unclear())
    graph, _ = make_graph(contextualizer, InMemorySaver())
    first, _ = run(graph, "what is a checkpointer?", thread_id="t1")
    assert first["documents"] == DOCS

    second, _ = run(graph, "explain that", thread_id="t1")

    assert second["documents"] == []


@pytest.mark.parametrize(
    ("question", "flagged"),
    [
        ("what is it used for?", True),
        ("explain that", True),
        ("what are they?", True),
        ("what about the other one?", True),
        ("what does this offer letter say?", True),  # checked; the LLM sees document names
        ("is that true?", True),  # "that" near the start: a reference
        ("what about that?", True),  # "that" at the end: a reference
        ("what is a node that routes?", False),  # "that" as grammar: not checked at all
        ("what is the clause that covers notice?", False),
        ("how does that work?", True),
        ("explain that in simple words", True),  # "in simple words" doesn't say what "that" is
        ("is that what the letter says?", True),
        ("what is that thing where the graph decides where to go next?", False),  # it describes itself
        ("is that rule about notice periods strict?", False),
        ("what is a checkpointer?", False),
        ("Hello, VoiceGraph!", False),
        ("is Italy in Europe?", False),  # word boundaries: "It" inside "Italy" doesn't count
    ],
)
def test_vagueness_prefilter(question, flagged):
    assert might_be_vague(question) is flagged


def test_the_clarity_check_sees_the_document_names():
    """Live: "what company issued this offer letter?" got "which offer letter?"
    because the check couldn't see that exactly one offer letter is loaded."""
    messages = contextualize_messages("what company issued this offer letter?", [], ["offer_2024.pdf"])
    assert "The user's documents: offer_2024.pdf" in messages[-1].content
    empty = contextualize_messages("q", [], [])
    assert "The user's documents: (none)" in empty[-1].content


def test_an_unclear_verdict_without_a_vague_reference_is_overruled():
    """Live: "who works in Chennai?" mid-conversation was asked back. With no
    vague reference in the question, it goes to search as asked."""
    contextualizer = ScriptedContextualizer(unclear("What do you mean by that?"))
    graph, retriever = make_graph(contextualizer, InMemorySaver())
    final, path = run(graph, "who works in Chennai?", thread_id="t1")

    assert "clarify" not in path
    assert retriever.seen_queries == ["who works in Chennai?"]


def test_the_next_step_is_chosen_before_the_rewrite():
    """Written first, a rewrite lets the model invent a subject and then call the
    question clear. And a docstring would be sent to the model with the format."""
    fields = list(Contextualized.model_fields)
    assert fields.index("next_step") < fields.index("question")
    assert Contextualized.__doc__ is None


def test_file_names_never_reach_the_search_or_the_answer():
    """Live: a rewrite inserted "acme_policy.pdf"; it stuck to the next
    follow-up (wrong document searched) and was read aloud."""
    contextualizer = ScriptedContextualizer(clear("Which of the plans in the acme_policy.pdf document is cheapest?"))
    graph, retriever = make_graph(contextualizer, InMemorySaver())
    run(graph, "what plans are there?", thread_id="t1")
    final, _ = run(graph, "which one is cheapest?", thread_id="t1")

    assert retriever.seen_queries[-1] == "Which of the plans in the acme policy document is cheapest?"
    assert final["question"] == "Which of the plans in the acme policy document is cheapest?"


def test_a_first_message_keeps_the_users_words():
    """Eval set: rewriting a first message (nothing to resolve) sometimes
    dropped the second half of a two-part question."""
    question = "how many sick leave days do I get, and how long is probation?"
    contextualizer = ScriptedContextualizer(clear("How many sick leave days do I get?"))
    graph, retriever = make_graph(contextualizer)
    final, _ = run(graph, question)

    assert final["question"] == question and retriever.seen_queries == [question]


def small_talk(reply: str = "You're welcome!") -> Contextualized:
    return Contextualized(is_small_talk=True, reply=reply, next_step="search")


def test_small_talk_gets_a_short_reply_and_no_search():
    """Live: "Okay. Got it." was asked "what would you like to know more about?"."""
    contextualizer = ScriptedContextualizer(small_talk("Glad that helped!"))  # turn 1 makes no call
    graph, retriever = make_graph(contextualizer, InMemorySaver())
    run(graph, "what is a checkpointer?", thread_id="t1")
    final, path = run(graph, "Okay. Got it. Thanks.", thread_id="t1")

    assert path == ["contextualize_question", "clarify"]
    assert retriever.seen_queries == ["what is a checkpointer?"]
    assert final["messages"][-1].content == "Glad that helped!"
    assert final["small_talk"] is True


def test_thanks_as_a_first_message_is_checked_too():
    contextualizer = ScriptedContextualizer(small_talk())
    graph, retriever = make_graph(contextualizer)
    final, path = run(graph, "thanks a lot")

    assert len(contextualizer.calls) == 1 and retriever.seen_queries == []


@pytest.mark.parametrize(
    "question",
    ["okay, so what is the notice period?", "thanks, now tell me about the bonus", "great. explain clause 4"],
)
def test_a_small_talk_verdict_never_swallows_a_question(question):
    """GUARD: a question word or "?" means search, whatever the model says."""
    contextualizer = ScriptedContextualizer(small_talk())
    graph, retriever = make_graph(contextualizer, InMemorySaver())
    final, path = run(graph, question, thread_id="t1")

    assert "clarify" not in path and retriever.seen_queries == [question]
    assert final["small_talk"] is False


@pytest.mark.parametrize(
    ("question", "asks"),
    [
        ("can you search the web if I do not accept the offer?", True),
        ("search online for the notice period rules", True),
        ("look it up online", True),
        ("check on the internet what Xcelerate is", True),
        ("google it", True),
        ("check if online payments are allowed", False),
        ("what does the letter say about internet use?", False),
        ("what is the web search gate?", False),
        ("So is it possible for you to check it over the web?", True),  # live: missed by the first version
        ("can you look this up on the internet", True),
        ("find it online", True),
        ("search on google for the notice rules", True),
        ("do a web search for NWT policies", True),
        ("Can you look at the web policy section?", False),  # "the web" leads into a noun: not a request
        ("I checked the internet already, what does the letter say?", False),
        ("Is internet access reimbursed?", False),
    ],
)
def test_explicit_web_requests_are_recognised(question, asks):
    assert asks_for_web(question) is asks


def test_asking_for_the_web_pre_approves_it_and_the_request_is_not_searched():
    contextualizer = ScriptedContextualizer(clear("What happens if I do not accept the offer?"))
    graph, retriever = make_graph(contextualizer)
    final, _ = run(graph, "can you search the web what happens if I do not accept the offer")

    assert final["web_search_approved"] is True
    assert retriever.seen_queries == ["What happens if I do not accept the offer?"]  # documents first


def test_web_approval_still_resets_on_the_next_question():
    contextualizer = ScriptedContextualizer(clear("What is X?"), clear("What is Y?"))
    graph, _ = make_graph(contextualizer, InMemorySaver())
    run(graph, "search the web for what X is", thread_id="t1")
    final, _ = run(graph, "and what is Y?", thread_id="t1")

    assert final["web_search_approved"] is False


def compound(question: str, *parts: str) -> Contextualized:
    return Contextualized(next_step="search", question=question, parts=list(parts))


@pytest.mark.parametrize(
    ("question", "flagged"),
    [
        ("what happens if I fail the test, and what if I decline the offer?", True),
        ("What is the notice period? Is it negotiable?", True),
        ("what is the notice period and how is it calculated", True),
        ("what is the notice period?", False),
        ("can I leave immediately if I get another job offer?", False),
        ("Okay so I want to know, like, let's say that if I accept the letter and then I am "
         "asked to relocate to another city, then what will happen to my joining date", True),  # 25+ words
    ],
)
def test_compound_prefilter(question, flagged):
    assert might_be_compound(question) is flagged


def test_each_part_of_a_compound_question_is_searched():
    """Live: two questions searched as one sentence found 1 chunk in 3 searches."""
    question = "what happens if I fail the test, and what if I decline the offer?"
    contextualizer = ScriptedContextualizer(compound(
        "What happens if I fail the test, and what happens if I decline the offer?",
        "What happens if I fail the test?", "What happens if I decline the offer?",
    ))
    graph, retriever = make_graph(contextualizer)
    final, _ = run(graph, question)

    assert len(contextualizer.calls) == 1  # a first message, checked because it looks compound
    assert retriever.seen_queries == ["What happens if I fail the test?", "What happens if I decline the offer?"]
    assert final["documents"] == DOCS  # the same chunk from both searches, kept once
    assert final["question"] == question  # answered as a whole, in the user's words


def test_a_single_part_is_just_the_question_and_parts_never_carry_over():
    contextualizer = ScriptedContextualizer(
        compound("What is X and how is it used?", "What is X and how is it used?"),
        compound("What is Y?", "What is Y?", "How is Y used?"),
        clear("And Z?"),
    )
    graph, retriever = make_graph(contextualizer, InMemorySaver())
    run(graph, "what is X and how is it used?", thread_id="t1")
    run(graph, "what is Y, and how is it used?", thread_id="t1")
    final, _ = run(graph, "and Z?", thread_id="t1")

    assert retriever.seen_queries == ["what is X and how is it used?", "What is Y?", "How is Y used?", "And Z?"]
    assert final["sub_questions"] == []
