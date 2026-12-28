"""Stage 6 tests — VoiceSession: what is said, and when. Fully offline.

The REAL graph (built from fakes, with InMemorySaver) runs behind a fake
Voice that records every utterance and filler, so tests assert the actual
spoken output: the draft verified mode must never say, the correction
streaming mode must say, fillers, the spoken web-search gate, barge-in.
"""

import asyncio
import time

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.build import build_graph
from app.graph.nodes.contextualize_question import Contextualized
from app.graph.nodes.reflect import Reflection
from app.voice.deepgram import TurnEvent
from app.voice.session import CORRECTION, GATE_ASK, GATE_REASK, GOODBYE, UNVERIFIED_CAVEAT, EchoGuard, Spoken, VoiceSession

pytestmark = pytest.mark.anyio

DOCS = [Document(page_content="Canberra is the capital.", metadata={"source": "au.md"})]
WEB = [Document(page_content="Canberra (web).", metadata={"source": "web: https://example.org"})]


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeVoice:
    def __init__(self, seconds_per_sentence: float = 0.0):
        self.seconds = seconds_per_sentence
        self.log: list[tuple[str, str]] = []
        self.stops = 0
        self._speaking = False
        self._stopped = False

    @property
    def speaking(self):
        return self._speaking

    async def say(self, text):
        self._speaking, self._stopped = True, False
        self.log.append(("say", text))
        await asyncio.sleep(self.seconds)
        self._speaking = False
        return Spoken(time.monotonic(), not self._stopped)

    async def play_filler(self, key):
        self.log.append(("filler", key))
        return Spoken(time.monotonic(), True)

    async def stop(self):
        self.stops += 1
        self._stopped = True

    def said(self):
        return [text for kind, text in self.log if kind == "say"]


class ScriptedCritic:
    def __init__(self, *verdicts):
        self.verdicts = list(verdicts)

    def __call__(self, question, documents, answer):
        grounded = self.verdicts.pop(0) if self.verdicts else True
        return Reflection(critique="" if grounded else "Unsupported claim.", grounded=grounded)


def clear(question, history):
    return Contextualized(next_step="search", question=question)


def make_graph(*, answers=("Canberra is the capital [1]. It was chosen in 1908.",), grader=None,
               critic=None, contextualizer=clear, max_generation_retries=None, web=False):
    return build_graph(
        model=GenericFakeChatModel(messages=iter([AIMessage(content=a) for a in answers])),
        grader_model=GenericFakeChatModel(
            messages=iter([AIMessage(content=f"rewrite {i}") for i in range(1, 10)])
        ),
        retriever=type("R", (), {"invoke": lambda self, q: list(DOCS)})(),
        grader=grader or (lambda question, query, doc: True),
        contextualizer=contextualizer,
        critic=critic or ScriptedCritic(),
        max_retrieval_retries=1,
        max_generation_retries=max_generation_retries,
        checkpointer=InMemorySaver(),
        searcher=(lambda query: list(WEB)) if web else None,
        corpus_description=lambda: "test docs",
    )


def session(graph, voice, **kwargs):
    kwargs.setdefault("filler_delay_s", 5.0)  # fillers off unless a test wants them
    return VoiceSession(graph, voice, thread_id="t1", log=lambda line: None, **kwargs)


async def turns(*items):
    """Yield TurnEvents for ("Kind", "text") items; numbers are pauses."""
    for item in items:
        if isinstance(item, (int, float)):
            await asyncio.sleep(item)
            continue
        kind, text = item
        yield TurnEvent(kind, text, 0, time.monotonic())


async def ask(sess, *texts):
    await sess.run(turns(*[("EndOfTurn", t) for t in texts]))


async def test_verified_mode_speaks_the_checked_answer_without_citations():
    voice = FakeVoice()
    sess = session(make_graph(), voice)
    await ask(sess, "what is the capital?")

    assert voice.said() == ["Canberra is the capital.", "It was chosen in 1908."]
    report = sess.reports[0].summary()
    assert report["answer_audio_s"] is not None and report["fillers"] == ["first_search"]


async def test_verified_mode_never_speaks_a_rejected_draft():
    voice = FakeVoice()
    graph = make_graph(answers=("Draft claim [1].", "Fixed answer [1]."), critic=ScriptedCritic(False, True))
    await ask(session(graph, voice, filler_delay_s=0), "q")

    assert voice.said() == ["Fixed answer."]
    assert ("filler", "double_check") in voice.log


async def test_streaming_mode_speaks_early_and_corrects_itself_aloud():
    voice = FakeVoice()
    graph = make_graph(answers=("Draft claim [1].", "Fixed answer [1]."), critic=ScriptedCritic(False, True))
    await ask(session(graph, voice, speak_mode="streaming"), "q")

    assert voice.said() == ["Draft claim.", CORRECTION, "Fixed answer."]
    assert voice.stops == 1


ANSWERS = tuple(f"Answer number {i} [1]." for i in range(1, 8))


def slow_grader(question, query, doc):
    time.sleep(0.3)  # grading is the slowest node live
    return True


async def test_the_first_search_says_let_me_check_your_documents_once():
    voice = FakeVoice()
    await ask(session(make_graph(answers=ANSWERS), voice), "first question", "second question")

    fillers = [text for kind, text in voice.log if kind == "filler"]
    assert fillers == ["first_search"]  # fast second turn: no filler at all
    assert voice.log[0] == ("filler", "first_search")


async def test_later_slow_turns_get_a_rotating_filler_after_the_delay():
    voice = FakeVoice()
    graph = make_graph(answers=ANSWERS, grader=slow_grader)
    await ask(session(graph, voice, filler_delay_s=0.05), "q1", "q2", "q3", "q4")

    fillers = [text for kind, text in voice.log if kind == "filler"]
    assert fillers == ["first_search", "wait_moment", "wait_looking", "wait_second"]


async def test_no_filler_on_a_clarifying_question_even_when_slow():
    def slow_unclear(question, history):
        time.sleep(0.3)
        return Contextualized(next_step="ask_back", clarifying_question="What does it refer to?")

    voice = FakeVoice()
    await ask(session(make_graph(contextualizer=slow_unclear), voice, filler_delay_s=0.05), "what is it?")

    assert voice.log == [("say", "What does it refer to?")]


async def test_still_looking_only_once_past_the_delay():
    retry_then_ok = lambda question, query, doc: query == "rewrite 1"  # noqa: E731
    patient, eager = FakeVoice(), FakeVoice()
    await ask(session(make_graph(grader=retry_then_ok), patient, filler_delay_s=5.0), "q")
    await ask(session(make_graph(grader=retry_then_ok), eager, filler_delay_s=0), "q")

    assert ("filler", "still_looking") not in patient.log  # the retry came fast
    assert ("filler", "still_looking") in eager.log
    assert eager.said() == ["Canberra is the capital.", "It was chosen in 1908."]


async def test_the_web_gate_is_asked_and_answered_by_voice():
    voice = FakeVoice()
    graph = make_graph(
        answers=("According to a web search, it's Canberra [1].",),
        grader=lambda question, query, doc: False, web=True,
    )
    sess = session(graph, voice)
    await ask(sess, "capital of australia?", "yes go ahead")

    proposal, ask_line, answer = voice.said()
    assert proposal.startswith("I couldn't find that in your documents") and proposal.endswith("?")
    assert ask_line == GATE_ASK
    assert answer == "According to a web search, it's Canberra."
    assert sess.pending_gate is None


async def test_an_unclear_gate_reply_is_asked_once_then_treated_as_no():
    voice = FakeVoice()
    graph = make_graph(answers=("I don't have enough information.",), grader=lambda q, s, d: False, web=True)
    sess = session(graph, voice)
    await ask(sess, "capital of australia?", "hmm", "maybe later")

    said = voice.said()
    assert said[2] == GATE_REASK
    assert said[-1] == "I don't have enough information."  # declined: honest refusal
    state = await graph.aget_state({"configurable": {"thread_id": "t1"}})
    assert state.values["web_search_approved"] is False


async def test_clarifying_questions_are_spoken():
    voice = FakeVoice()
    unclear = lambda question, history: Contextualized(  # noqa: E731
        next_step="ask_back", clarifying_question="What does it refer to?"
    )
    await ask(session(make_graph(contextualizer=unclear), voice), "what is it used for?")

    assert voice.said() == ["What does it refer to?"]


async def test_an_unverified_answer_carries_a_spoken_caveat():
    voice = FakeVoice()
    graph = make_graph(answers=("Shaky claim [1].",), critic=ScriptedCritic(False), max_generation_retries=0)
    await ask(session(graph, voice), "q")

    assert voice.said() == ["Shaky claim.", UNVERIFIED_CAVEAT]


@pytest.mark.parametrize("barge_in", [True, False])
async def test_barge_in_stops_playback_only_when_enabled(barge_in):
    voice = FakeVoice(seconds_per_sentence=0.3)
    sess = session(make_graph(), voice, barge_in=barge_in)
    # The user asks, then talks over the first spoken sentence.
    await sess.run(turns(("EndOfTurn", "q"), 0.15, ("Update", "wait stop please")))

    if barge_in:
        assert voice.stops == 1
        assert voice.said() == ["Canberra is the capital."]  # the second sentence was dropped
    else:
        assert voice.stops == 0
        assert voice.said() == ["Canberra is the capital.", "It was chosen in 1908."]


async def test_my_own_voice_does_not_barge_in():
    """Seen live without headphones: the mic hears the speaker. Words that
    match what VoiceGraph is saying are echo, not the user."""
    voice = FakeVoice(seconds_per_sentence=0.3)
    sess = session(make_graph(), voice, barge_in=True)
    await sess.run(turns(("EndOfTurn", "q"), 0.15, ("Update", "canberra is the")))

    assert voice.stops == 0
    assert voice.said() == ["Canberra is the capital.", "It was chosen in 1908."]


async def test_my_own_voice_is_not_taken_as_a_new_question():
    """Seen live: the filler "Let me check your documents." came back as
    "Let me check your dog." and became a question — an endless loop."""
    voice = FakeVoice()
    sess = session(make_graph(), voice)
    await sess.run(turns(("EndOfTurn", "q"), 0.05, ("EndOfTurn", "Let me check your dog.")))

    assert len(sess.reports) == 1  # the echo never became a turn


async def test_a_short_yes_after_a_question_mentioning_yes_is_not_echo():
    voice = FakeVoice()
    graph = make_graph(answers=("Web answer [1].",), grader=lambda q, s, d: False, web=True)
    sess = session(graph, voice)
    await ask(sess, "capital of australia?", "hmm", "yes")  # re-ask says "...say yes or no."

    assert voice.said()[2] == GATE_REASK
    assert voice.said()[-1] == "Web answer."


async def test_a_thread_paused_at_the_gate_is_resumed_by_voice():
    graph = make_graph(answers=("Web answer [1].",), grader=lambda q, s, d: False, web=True)
    await ask(session(graph, FakeVoice()), "capital of australia?")  # pauses at the gate

    voice = FakeVoice()  # "restart": a new session on the same thread
    resumed = session(graph, voice)
    await resumed.start()
    await ask(resumed, "yes")

    assert voice.said()[0].startswith("I couldn't find that in your documents")
    assert voice.said()[-1] == "Web answer."


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def guard_after(*utterances):
    """An EchoGuard that heard VoiceGraph say each (text, start, end)."""
    clock = Clock()
    guard = EchoGuard(clock)
    for text, start, end in utterances:
        clock.now = start
        entry = guard.started(text)
        if end is not None:
            clock.now = end
            guard.ended(entry)
    return guard, clock


ANSWER = "If you cancel within 7 days you get a full refund. If you do not cancel, I can't say what will happen."


def test_a_turn_that_starts_after_i_fell_silent_is_the_user_whatever_the_words():
    """Live, with headphones: the user's follow-up reused the answer's words
    and was dropped as echo."""
    guard, clock = guard_after((ANSWER, 0.0, 8.0))
    clock.now = 14.0
    reused = "can you search the web if I do not cancel, what will happen"
    assert not guard.is_echo(reused, turn_started_at=11.0)
    assert guard.is_echo("if you do not cancel I can't say what will happen", turn_started_at=6.5)


def test_word_order_matters_not_just_shared_words():
    guard, clock = guard_after((ANSWER, 0.0, 8.0))
    clock.now = 9.0
    assert not guard.is_echo("can you search the web if I do not cancel, what will happen")  # no start time


def test_an_echo_spanning_two_utterances_is_caught():
    """Live: "Give me a second. Still looking" — two fillers, one echo."""
    guard, clock = guard_after(("Give me a second.", 0.0, 1.0), ("Still looking.", 1.2, 2.0))
    clock.now = 3.0
    assert guard.is_echo("Give me a second. Still looking?", turn_started_at=0.6)


def test_the_start_of_the_sentence_playing_is_echo():
    """Live: "According to" (the answer just starting) barged in on itself."""
    guard, clock = guard_after(("According to a web search, it's Canberra.", 0.0, None))
    clock.now = 0.8
    assert guard.is_echo("According to", turn_started_at=0.5)
    assert not guard.is_echo("wait stop", turn_started_at=0.5)


async def test_goodbye_ends_the_session():
    voice = FakeVoice()
    sess = session(make_graph(), voice)
    await ask(sess, "what is the capital?", "Okay. Bye.", "this is never heard")

    assert len(sess.reports) == 2 and sess.closed
    assert voice.said()[-1] == GOODBYE


async def test_small_talk_is_answered_without_a_filler_or_a_search():
    def chatty(question, history):
        return Contextualized(is_small_talk=True, reply="You're welcome!", next_step="search")

    voice = FakeVoice()
    await ask(session(make_graph(contextualizer=chatty), voice, filler_delay_s=0), "thanks a lot")

    assert voice.log == [("say", "You're welcome!")]


async def test_a_gate_reply_with_its_own_question_runs_that_question():
    """Live: "Uh, no. No. ... can I freelance while working there?" was a NO
    and the question was lost."""
    voice = FakeVoice()
    answers = ("I don't have enough information.", "Freelancing needs approval [1].")
    calls = iter([False, False, True])  # turn 1: nothing relevant -> gate; turn 2: found
    graph = make_graph(answers=answers, grader=lambda q, s, d: next(calls), web=True)
    sess = session(graph, voice)
    await ask(sess, "capital of australia?", "Uh, no. No. Can I freelance while working there instead?")

    proposal, _, answer = voice.said()
    assert proposal.startswith("I couldn't find that in your documents")
    assert answer == "Freelancing needs approval."  # the quiet refusal was never spoken
    state = await graph.aget_state({"configurable": {"thread_id": "t1"}})
    assert not state.interrupts
    assert state.values["messages"][-2].content == "Can I freelance while working there instead?"


async def test_asking_for_the_web_skips_the_question_but_not_the_documents():
    voice = FakeVoice()
    retrieved = []

    def grader(question, query, doc):
        retrieved.append(query)
        return False

    graph = make_graph(answers=("According to a web search, it's Canberra [1].",), grader=grader, web=True)
    await ask(session(graph, voice), "search the web for the capital of australia")

    assert retrieved  # the documents were searched first
    assert ("filler", "searching_web") in voice.log
    assert voice.said() == ["According to a web search, it's Canberra."]  # no "Should I search the web?"


async def test_an_acknowledgement_at_the_gate_is_not_a_yes():
    """Live: "Okay. Got it. Thanks." approved a web search."""
    voice = FakeVoice()
    graph = make_graph(answers=("Web answer [1].",), grader=lambda q, s, d: False, web=True)
    sess = session(graph, voice)
    await ask(sess, "capital of australia?", "Okay. Got it. Thanks.")

    assert voice.said()[-1] == GATE_REASK
    assert sess.pending_gate is not None  # still waiting for a real yes or no
