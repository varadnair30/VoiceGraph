"""VoiceSession — spoken turns over the SAME graph the terminal and the API use.

    🎤 Flux STT ──EndOfTurn──► graph.astream (TurnTelemetry events) ──► speech ──► Flux TTS ──► 🔊

The graph doesn't know it's talking to a voice (the roadmap's "I/O-agnostic
graph"): this session only consumes the Stage 5 events (node / token /
answer_retracted / unverified / interrupt / final) and decides what to SAY,
and WHEN.

SPEAK MODES (the decision Stage 5 deferred — spoken audio can't be unsaid):
  verified   wait for `final` (reflect passed), then speak sentence by
             sentence. Never speaks a wrong draft; costs latency. The default.
  streaming  speak each sentence as `generate` produces it; if reflect
             rejects, stop and say "Sorry, let me correct that." before the
             corrected answer. Lower latency, occasional spoken corrections.
  The per-turn latency report is what decides between them.

FILLERS (pre-generated clips, played instantly) — the user's rule after the
first real session, where "Let me check your documents." on EVERY turn was
grating and even DELAYED fast replies (a clarifying question ready at 1.3s
waited behind a 1.8s clip):
  "Let me check your documents."  the session's FIRST document search, as
                                  soon as it starts
  "One moment." / "Let me look    a later turn still silent `filler_delay_s`
   into that." / "Give me a        (default 3s) after the user stopped —
   second."                       rotating, never the same twice in a row
  "Still looking."                a retry, if already past the delay
  "Let me double-check that."     verified mode, reflect rejected a draft,
                                  if already past the delay
  "Let me search the web."        the web search was approved (said yes, or
                                  asked for it in the question)
  Never on clarify or small-talk turns (nothing is searched), never once the
  answer started.

ECHO GUARD — seen live: with barge-in on and NO headphones, the mic heard
VoiceGraph's own filler, Flux transcribed it as "Let me check your dog", and
each mis-hearing became a new question: an endless loop. Everything
VoiceGraph says is remembered; a transcript is echo only if
  1. TIMING: VoiceGraph was audible when the turn STARTED (Flux's
     StartOfTurn), give or take a second of transcription delay. An echo
     starts while the speaker plays; a turn that starts after VoiceGraph
     fell silent is the user, whatever the words. (Live, with headphones:
     the user's follow-up "...if I do not accept the offer letter, what will
     happen?" reused the answer's words and was dropped as echo.)
  2. WORDS, IN ORDER: the transcript is a stretch of what VoiceGraph said
     around then — all of it joined, so an echo spanning two fillers ("Give
     me a second. Still looking") matches, and a partial ("According to")
     matches the start of the sentence playing. Single words never count:
     a "yes" after "...please say yes or no" is the user.
Only NON-echo words can barge in.

BARGE-IN (barge_in=True; headphones still recommended): Flux's partial
transcript (`Update`) while VoiceGraph is speaking — at least two words that
aren't an echo — stops playback and tells Flux TTS to Interrupt. A bare
StartOfTurn no longer does (that was the speaker's own sound). The graph
run, if any, still completes and is checkpointed; its remaining speech is
dropped.

THE WEB-SEARCH GATE BY VOICE: the interrupt() proposal is spoken, followed by
"Please say yes or no." (a bare "okay" is not an answer); the user's
next turn is read by parse_yes_no — yes resumes with Command(resume=True),
no with False, unclear gets ONE re-ask and is then treated as no. Fails
closed. A thread left paused (process quit) is picked up on start.
A reply that carries its own question ("No. Can I freelance while working
there?") declines quietly and runs as that question (gate_reply_question).

GOODBYE: "Okay, bye" / "That will be all" ends the session (is_goodbye).
Spoken questions are searched without "uh", "like," and "okay so"
(clean_spoken); the "You:" line shows what was actually said.

LATENCY REPORT per turn, measured from Flux's EndOfTurn: time to the first
sound (filler or answer), time to the first word of the ANSWER, and the
graph's own time-to-first-token and total.

ON_EVENT (Stage 7, the browser's voice mode): an optional callback gets the
same turn events the typed chat streams — {"type": "user", "text"} when a
turn starts, then every telemetry event (node / token / interrupt / final
...) — plus {"type": "note", "kind": reask | assumed_no | goodbye, "text"}
for what is said outside the graph. The web UI renders voice turns exactly like
typed ones.
"""

import asyncio
import re
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Protocol

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from app.api.events import TurnTelemetry
from app.voice.deepgram import TurnEvent
from app.voice.text import (
    SentenceBuffer,
    clean_spoken,
    gate_reply_question,
    is_goodbye,
    parse_yes_no,
    speakable,
    split_sentences,
)

STREAM_MODES = ["updates", "messages", "values"]

FILLERS = {
    "first_search": "Let me check your documents.",
    "wait_moment": "One moment.",
    "wait_looking": "Let me look into that.",
    "wait_second": "Give me a second.",
    "still_looking": "Still looking.",
    "double_check": "Let me double-check that.",
    "searching_web": "Let me search the web.",
}
WAIT_FILLERS = ("wait_moment", "wait_looking", "wait_second")
CORRECTION = "Sorry, let me correct that."
UNVERIFIED_CAVEAT = "I couldn't fully verify that against your documents."
GATE_ASK = "Please say yes or no."  # after the proposal: an "okay" is not an answer
GATE_REASK = "Sorry, I didn't catch that. Should I search the web? Please say yes or no."
GATE_ASSUMED_NO = "I'll take that as a no."
ERROR_REPLY = "Sorry, something went wrong on my side."
GOODBYE = "Goodbye!"
SEARCH_NODES = {"retrieve", "propose_web_search", "web_search"}


@dataclass
class Spoken:
    first_audio_at: float | None  # monotonic time the first audio was played
    completed: bool  # False if cut off by barge-in


class Voice(Protocol):
    @property
    def speaking(self) -> bool: ...
    async def say(self, text: str) -> Spoken: ...
    async def play_filler(self, key: str) -> Spoken: ...
    async def stop(self) -> None: ...


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


class EchoGuard:
    """Remembers what VoiceGraph said; flags transcripts that are really its
    own voice coming back through the microphone (see ECHO GUARD above)."""

    GRACE_S = 1.0  # Flux reports a turn's start a little after the sound began
    WINDOW_S = 6.0  # no start time known: an utterance can echo this long after it

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._spoken: deque = deque(maxlen=8)  # [words, started_at, ended_at or None]

    def started(self, text: str) -> list:
        entry = [_words(text), self.clock(), None]
        self._spoken.append(entry)
        return entry

    def ended(self, entry: list) -> None:
        entry[2] = self.clock()

    def _audible_at(self, t: float) -> bool:
        return any(
            started <= t and (ended is None or t <= ended + self.GRACE_S)
            for _, started, ended in self._spoken
        )

    def is_echo(self, transcript: str, turn_started_at: float | None = None) -> bool:
        heard = _words(transcript)
        if len(heard) < 2:
            return False  # echoes are phrases; a lone "yes" is the user
        if turn_started_at is None:
            now = self.clock()
            recent = [w for w, _, ended in self._spoken if ended is None or now - ended <= self.WINDOW_S]
        else:
            if not self._audible_at(turn_started_at):
                return False  # I was silent when this turn began: it's the user
            recent = [w for w, _, ended in self._spoken if ended is None or ended + self.GRACE_S >= turn_started_at]
        said = [word for words in recent for word in words]
        blocks = SequenceMatcher(None, heard, said, autojunk=False).get_matching_blocks()
        in_order = sum(block.size for block in blocks) / len(heard)
        return in_order >= (2 / 3 if len(heard) <= 3 else 0.8)


@dataclass
class TurnReport:
    question: str
    end_of_turn_at: float
    first_audio_at: float | None = None
    answer_audio_at: float | None = None
    fillers: list[str] = field(default_factory=list)
    graph_time_to_first_token: float | None = None
    graph_seconds: float | None = None

    def summary(self) -> dict:
        def since_eot(t):
            return None if t is None else round(t - self.end_of_turn_at, 3)

        return {
            "first_sound_s": since_eot(self.first_audio_at),
            "answer_audio_s": since_eot(self.answer_audio_at),
            "graph_first_token_s": self.graph_time_to_first_token,
            "graph_total_s": self.graph_seconds,
            "fillers": self.fillers,
        }


class _Speech:
    """One turn's speech, in order: fillers and answer sentences go through
    a single worker, so nothing overlaps and the order is the order queued."""

    def __init__(self, session: "VoiceSession", report: TurnReport):
        self.session = session
        self.report = report
        self.items: asyncio.Queue = asyncio.Queue()
        self.anything_queued = False
        self.answer_queued = False
        self.search_started = asyncio.Event()  # set once the turn starts searching
        self.fillers_used: set[str] = set()
        self.worker = asyncio.create_task(self._work())

    def elapsed(self) -> float:
        return time.monotonic() - self.report.end_of_turn_at

    def say(self, text: str, *, answer: bool = True) -> None:
        if text:
            self.anything_queued = True
            self.answer_queued = self.answer_queued or answer
            self.items.put_nowait(("text", text, answer))

    def filler(self, key: str, *, min_elapsed: float = 0.0) -> None:
        if key in self.fillers_used or self.answer_queued or self.elapsed() < min_elapsed:
            return
        self.fillers_used.add(key)
        self.anything_queued = True
        self.items.put_nowait(("filler", key, False))

    async def stop_now(self) -> None:
        while not self.items.empty():
            self.items.get_nowait()
        await self.session.voice.stop()

    async def _work(self) -> None:
        voice, echo = self.session.voice, self.session.echo
        while (item := await self.items.get()) is not None:
            kind, value, answer = item
            if self.session.cancel_speech:
                continue  # barged in: drop the rest of this turn's speech
            entry = echo.started(FILLERS[value] if kind == "filler" else value)
            try:
                if kind == "filler":
                    spoken = await voice.play_filler(value)
                    self.report.fillers.append(value)
                else:
                    spoken = await voice.say(value)
            finally:
                echo.ended(entry)
            if spoken.first_audio_at is not None:
                if self.report.first_audio_at is None:
                    self.report.first_audio_at = spoken.first_audio_at
                if answer and self.report.answer_audio_at is None:
                    self.report.answer_audio_at = spoken.first_audio_at

    async def finish(self) -> None:
        self.items.put_nowait(None)
        await self.worker


class VoiceSession:
    def __init__(
        self,
        graph,
        voice: Voice,
        *,
        thread_id: str,
        speak_mode: str = "verified",
        barge_in: bool = False,
        filler_delay_s: float = 3.0,
        before_turn: Callable[[], None] | None = None,
        log: Callable[[str], None] = print,
        on_event: Callable[[dict], None] | None = None,
    ):
        self.graph = graph
        self.voice = voice
        self.config = {"configurable": {"thread_id": thread_id}}
        self.speak_mode = speak_mode
        self.barge_in = barge_in
        self.filler_delay_s = filler_delay_s
        self.before_turn = before_turn
        self.log = log
        self.on_event = on_event or (lambda event: None)
        self.echo = EchoGuard()
        self.pending_gate: dict | None = None
        self.cancel_speech = False
        self.reports: list[TurnReport] = []
        self._reasked = False
        self.closed = False  # the user said goodbye
        self._searched_once = False
        self._last_wait: str | None = None
        self._turns: asyncio.Queue = asyncio.Queue()

    # ---- lifecycle ---------------------------------------------------------------

    async def start(self) -> None:
        """A thread left paused at the web-search gate gets its proposal
        spoken again — the voice version of chat.py's resume."""
        snapshot = await self.graph.aget_state(self.config)
        if snapshot.interrupts:
            self.pending_gate = snapshot.interrupts[0].value
            self.log(f"[memory] paused at the web-search gate: {self.pending_gate['question']!r}")
            for text in (self.pending_gate["proposal"], GATE_ASK):
                entry = self.echo.started(text)
                await self.voice.say(text)
                self.echo.ended(entry)

    async def run(self, events: AsyncIterator[TurnEvent]) -> None:
        """Until the events end — or the user says goodbye."""
        listener = asyncio.create_task(self._listen(events))
        try:
            while not self.closed and (event := await self._turns.get()) is not None:
                await self.handle_turn(event)
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)

    async def _listen(self, events: AsyncIterator[TurnEvent]) -> None:
        """Runs alongside turns, so a barge-in is seen WHILE we're speaking."""
        started_at = None  # when the current turn began: the echo guard's timing test
        try:
            async for event in events:
                if event.kind == "StartOfTurn" or (started_at is None and event.kind == "Update"):
                    started_at = event.at
                if event.kind == "Update" and self.barge_in and self.voice.speaking:
                    if len(_words(event.transcript)) >= 2 and not self.echo.is_echo(event.transcript, started_at):
                        self.log(f"  [barge-in] heard {event.transcript!r} — stopping playback")
                        self.cancel_speech = True
                        await self.voice.stop()
                elif event.kind == "EndOfTurn":
                    turn_started_at, started_at = started_at, None
                    if not event.transcript:
                        continue
                    if self.echo.is_echo(event.transcript, turn_started_at):
                        self.log(f"  [echo] ignored {event.transcript!r} (that was my own voice)")
                        continue
                    self._turns.put_nowait(event)
        finally:
            self._turns.put_nowait(None)

    # ---- one turn ----------------------------------------------------------------

    async def handle_turn(self, event: TurnEvent) -> TurnReport:
        self.log(f"\nYou: {event.transcript}")
        self.on_event({"type": "user", "text": event.transcript})
        self.cancel_speech = False
        report = TurnReport(event.transcript, event.at)
        speech = _Speech(self, report)
        try:
            if is_goodbye(event.transcript):
                self.log(f"VoiceGraph: {GOODBYE}")
                self.on_event({"type": "note", "kind": "goodbye", "text": GOODBYE})
                speech.say(GOODBYE)
                self.closed = True
            elif (graph_input := await self._gate_answer(event.transcript, speech)) is not None:
                if self.before_turn is not None:
                    await asyncio.to_thread(self.before_turn)  # e.g. sync data/
                await self._run_graph(graph_input, speech, report)
        except Exception as exc:  # noqa: BLE001 — a voice loop must keep listening
            self.log(f"  [error] {type(exc).__name__}: {exc}")
            self.on_event({"type": "error", "error": type(exc).__name__, "message": str(exc)})
            speech.say(ERROR_REPLY)
        await speech.finish()
        self.reports.append(report)
        self.log(f"  [latency] {report.summary()}")
        return report

    async def _gate_answer(self, transcript: str, speech: _Speech):
        """New question -> graph input. Answer to a pending web-search
        proposal -> Command(resume=...), or None after a re-ask."""
        if self.pending_gate is not None and (question := gate_reply_question(transcript)) is not None:
            self.log("  [gate] your reply is a new question — not searching the web for the last one")
            await self._decline_quietly()
            transcript = question
        if self.pending_gate is None:
            return {"messages": [HumanMessage(content=clean_spoken(transcript))]}
        decision = parse_yes_no(transcript)
        if decision is None and not self._reasked:
            self._reasked = True
            self.on_event({"type": "note", "kind": "reask", "text": GATE_REASK})
            speech.say(GATE_REASK)
            return None
        if decision is None:
            self.on_event({"type": "note", "kind": "assumed_no", "text": GATE_ASSUMED_NO})
            speech.say(GATE_ASSUMED_NO, answer=False)
        self.pending_gate = None
        self._reasked = False
        return Command(resume=decision is True)

    async def _decline_quietly(self) -> None:
        """Close the pending gate with a NO, saying nothing: the graph writes
        its honest refusal to the history (true — the web wasn't searched),
        and the user's new question is answered next."""
        self.pending_gate = None
        self._reasked = False
        async for _ in self.graph.astream(Command(resume=False), self.config, stream_mode="updates"):
            pass

    async def _run_graph(self, graph_input, speech: _Speech, report: TurnReport) -> None:
        typed = graph_input["messages"][-1].content if isinstance(graph_input, dict) else report.question
        telemetry = TurnTelemetry(typed)
        buffer = SentenceBuffer()
        filler_timer = asyncio.create_task(self._wait_filler(speech))
        try:
            async for mode, chunk in self.graph.astream(graph_input, self.config, stream_mode=STREAM_MODES):
                for item in telemetry.feed(mode, chunk):
                    self.on_event(item)
                    await self._on_event(item, speech, buffer, report)
            for item in telemetry.finish():
                self.on_event(item)
                await self._on_event(item, speech, buffer, report)
        finally:
            filler_timer.cancel()

    async def _wait_filler(self, speech: _Speech) -> None:
        """A rotating "One moment." if a SEARCH turn is still silent after the
        delay. Not on the turn that already said "Let me check your documents."."""
        await asyncio.sleep(max(0.0, self.filler_delay_s - speech.elapsed()))
        await speech.search_started.wait()  # a search that starts LATE still gets its filler
        if speech.anything_queued or "first_search" in speech.fillers_used:
            return
        last = WAIT_FILLERS.index(self._last_wait) if self._last_wait in WAIT_FILLERS else -1
        key = WAIT_FILLERS[(last + 1) % len(WAIT_FILLERS)]  # rotate: never the same twice in a row
        speech.filler(key)
        self._last_wait = key

    async def _on_event(self, event: dict, speech: _Speech, buffer: SentenceBuffer, report: TurnReport) -> None:
        kind = event["type"]
        if kind == "node":
            self._log_node(event)
            node = event["node"]
            if node == "contextualize_question" and not (event["clarify"] or event["small_talk"]):
                speech.search_started.set()
                if not self._searched_once:
                    self._searched_once = True
                    speech.filler("first_search")
            elif node in SEARCH_NODES:
                speech.search_started.set()
                if node == "propose_web_search" and event["approved"]:
                    speech.filler("searching_web")
            elif node == "generate" and self.speak_mode == "streaming":
                # The draft is complete: its LAST sentence has no successor to
                # mark its end, so flush it now — not after reflect and final.
                for sentence in buffer.flush():
                    speech.say(speakable(sentence))
            elif node == "transform_query":
                speech.filler("still_looking", min_elapsed=self.filler_delay_s)
            elif node == "reflect" and not event["grounded"] and self.speak_mode == "verified":
                speech.filler("double_check", min_elapsed=self.filler_delay_s)
        elif kind == "token" and self.speak_mode == "streaming":
            for sentence in buffer.feed(event["text"]):
                speech.say(speakable(sentence))
        elif kind == "answer_retracted" and self.speak_mode == "streaming":
            await speech.stop_now()
            buffer.reset()
            speech.say(CORRECTION)
        elif kind == "interrupt":
            self.pending_gate = event["proposal"]
            self._reasked = False
            self.log(f"VoiceGraph: {self.pending_gate['proposal']} {GATE_ASK}")
            speech.say(self.pending_gate["proposal"])
            speech.say(GATE_ASK)
        elif kind == "final":
            self._on_final(event, speech, buffer, report)
        elif kind == "error":
            self.log(f"  [error] {event['error']}: {event['message']}")
            speech.say(ERROR_REPLY)

    def _on_final(self, final: dict, speech: _Speech, buffer: SentenceBuffer, report: TurnReport) -> None:
        self.log(f"VoiceGraph: {final['answer']}")
        report.graph_time_to_first_token = final.get("time_to_first_token")
        report.graph_seconds = round(sum(t["seconds"] for t in final.get("timings", {}).values()), 3)
        if self.speak_mode == "streaming" and not final["clarification"]:
            for sentence in buffer.flush():
                speech.say(speakable(sentence))
        else:
            for sentence in split_sentences(speakable(final["answer"])):
                speech.say(sentence)
        if final["grounded"] is False:
            speech.say(UNVERIFIED_CAVEAT)

    def _log_node(self, event: dict) -> None:
        node = event["node"]
        details = {k: v for k, v in event.items() if k not in ("type", "node", "critique", "question")}
        if node == "reflect" and not event["grounded"]:
            details["critique"] = event["critique"][:80]
        self.log(f"  [{node}] {details}" if details else f"  [{node}]")
