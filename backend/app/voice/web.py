"""Stage 7: voice in the browser — the SAME VoiceSession, over a WebSocket.

    browser mic ──(16 kHz PCM, binary)──► /voice ──► Flux STT ──► VoiceSession ──► graph
    browser speaker ◄──(24 kHz PCM, binary)── Flux TTS ◄─────────────┘
    browser UI ◄──(JSON: ready / transcript / event / log / clear / bye)──┘

The Deepgram key never leaves the server; the browser only ever talks to
this API. The browser's own echo cancellation (getUserMedia
echoCancellation) removes most of VoiceGraph's voice from the mic before it
is sent — the problem that needed headphones in the terminal — and the
session's echo guard still drops what gets through.

Messages to the browser (JSON text frames):
  {"type": "ready", "thread_id"}           the session is listening
  {"type": "transcript", "text", "final"}  live captions from Flux
  {"type": "event", "event": {...}}        the turn events (user, node, token,
                                           interrupt, final, note, error) —
                                           rendered like a typed turn
  {"type": "clear"}                        stop playback NOW (barge-in, correction)
  {"type": "bye"}                          the user said goodbye; the session ended
  {"type": "error", "code", "message"}
Binary frames both ways are raw little-endian int16 mono PCM.

WebSpeaker: the browser plays the frames back to back, so when playback ends
is estimated from the audio sent (start + duration + a small network
margin). That estimate drives what the local Speaker's buffer drove in the
terminal: `speaking` (half-duplex muting, barge-in), `drained` (one sentence
after another), `played_ms` (what Flux is told was heard on an interrupt).
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass

from app.voice.deepgram import TurnEvent
from app.voice.output import FluxVoice
from app.voice.session import VoiceSession

BYTES_PER_SAMPLE = 2
MIC_RATE = 16000
ECHO_TAIL_S = 0.3  # half-duplex: keep the mic muted this long after playback
NETWORK_MARGIN_S = 0.15  # audio reaches the browser's speakers a little after we send it


class Link:
    """One ordered outgoing queue for a WebSocket: audio and JSON never
    interleave out of order, and nothing awaits the network mid-sentence."""

    def __init__(self):
        self.queue: asyncio.Queue = asyncio.Queue()

    def send(self, item: bytes | dict) -> None:
        self.queue.put_nowait(item)

    def close(self) -> None:
        self.queue.put_nowait(None)

    async def pump(self, send_bytes, send_json) -> None:
        while (item := await self.queue.get()) is not None:
            if isinstance(item, bytes):
                await send_bytes(item)
            else:
                await send_json(item)


class WebSpeaker:
    """The terminal Speaker's interface, playing in the browser instead."""

    def __init__(self, link: Link, sample_rate: int = 24000, clock=time.monotonic):
        self.link = link
        self.sample_rate = sample_rate
        self.clock = clock
        self._ends_at = 0.0  # when the audio sent so far finishes playing
        self._utterance_start: float | None = None
        self._utterance_seconds = 0.0

    def write(self, pcm: bytes) -> None:
        now = self.clock()
        start = max(now + NETWORK_MARGIN_S, self._ends_at)
        seconds = len(pcm) / (self.sample_rate * BYTES_PER_SAMPLE)
        if self._utterance_start is None:
            self._utterance_start = start
        self._ends_at = start + seconds
        self._utterance_seconds += seconds
        self.link.send(pcm)

    def clear(self) -> None:
        self.link.send({"type": "clear"})
        self._ends_at = self.clock()

    def start_utterance(self) -> None:
        self._utterance_start = None
        self._utterance_seconds = 0.0

    @property
    def busy(self) -> bool:
        return self.clock() < self._ends_at

    @property
    def last_audio_at(self) -> float:
        return min(self.clock(), self._ends_at)

    @property
    def played_ms(self) -> int:
        if self._utterance_start is None:
            return 0
        played = min(max(self.clock() - self._utterance_start, 0.0), self._utterance_seconds)
        return int(played * 1000)

    async def drained(self) -> None:
        while (left := self._ends_at - self.clock()) > 0:
            await asyncio.sleep(min(left, 0.05))


@dataclass
class WebVoiceConfig:
    """How to reach Deepgram — injectable, so tests run with fakes."""

    stt: Callable[[list[str]], AbstractAsyncContextManager]  # keyterms -> FluxSTT-like
    tts: Callable[[], AbstractAsyncContextManager]  # -> FluxTTS-like
    fillers: Callable[[object], Awaitable[dict]]  # tts -> {key: pcm}
    keyterms: Callable[[], list[str]] = lambda: []
    speak_mode: str = "verified"
    filler_delay_s: float = 3.0


def production_web_voice(chunk_texts: Callable[[], list[str]] | None) -> WebVoiceConfig:
    from app.config import settings
    from app.voice.deepgram import FluxSTT, FluxTTS
    from app.voice.keyterms import extract_keyterms, merge_keyterms
    from app.voice.output import load_fillers

    key = settings.deepgram_api_key

    def keyterms() -> list[str]:
        found = extract_keyterms(chunk_texts()) if chunk_texts and settings.voice_keyterms_from_docs else []
        return merge_keyterms(settings.voice_keyterms, found)

    return WebVoiceConfig(
        stt=lambda terms: FluxSTT(
            key, model=settings.voice_stt_model, eot_threshold=settings.voice_eot_threshold,
            eot_timeout_ms=settings.voice_eot_timeout_ms, keyterms=terms,
        ),
        tts=lambda: FluxTTS(key, model=settings.voice_tts_model),
        fillers=lambda tts: load_fillers(tts, settings.voice_tts_model, settings.voice_fillers_dir),
        keyterms=keyterms,
        speak_mode=settings.voice_speak_mode,
        filler_delay_s=settings.voice_filler_delay_ms / 1000,
    )


async def run_web_voice(
    websocket,
    config: WebVoiceConfig,
    graph,
    thread_id: str,
    *,
    barge_in: bool,
    before_turn: Callable[[], None] | None = None,
    log: Callable[[str], None] = lambda line: None,
) -> None:
    """One browser voice session, until the browser disconnects or the user says goodbye."""
    link = Link()
    sender = asyncio.create_task(link.pump(websocket.send_bytes, websocket.send_json))
    try:
        terms = await asyncio.to_thread(config.keyterms)
        async with config.tts() as tts, config.stt(terms) as stt:
            fillers = await config.fillers(tts)
            speaker = WebSpeaker(link, sample_rate=getattr(tts, "sample_rate", 24000))
            voice = FluxVoice(tts, speaker, fillers)
            session = VoiceSession(
                graph, voice, thread_id=thread_id, speak_mode=config.speak_mode, barge_in=barge_in,
                filler_delay_s=config.filler_delay_s, before_turn=before_turn, log=log,
                on_event=lambda event: link.send({"type": "event", "event": event}),
            )

            async def captions(events: AsyncIterator[TurnEvent]) -> AsyncIterator[TurnEvent]:
                async for event in events:
                    if event.kind in ("Update", "EndOfTurn") and event.transcript:
                        link.send({"type": "transcript", "text": event.transcript, "final": event.kind == "EndOfTurn"})
                    yield event

            async def microphone() -> None:
                """Browser audio -> Flux; half-duplex sends silence while we speak."""
                while True:
                    message = await websocket.receive()
                    if message["type"] == "websocket.disconnect":
                        return
                    chunk = message.get("bytes")
                    if chunk is None:
                        try:
                            if json.loads(message.get("text") or "{}").get("type") == "stop":
                                return
                        except ValueError:
                            pass
                        continue
                    muted = not barge_in and (voice.speaking or time.monotonic() - speaker.last_audio_at < ECHO_TAIL_S)
                    await stt.send_audio(bytes(len(chunk)) if muted else chunk)

            link.send({"type": "ready", "thread_id": thread_id, "keyterms": len(terms)})
            await session.start()
            mic = asyncio.create_task(microphone())
            talk = asyncio.create_task(session.run(captions(stt.events())))
            done, _ = await asyncio.wait({mic, talk}, return_when=asyncio.FIRST_COMPLETED)
            if talk in done and session.closed:
                await speaker.drained()  # let "Goodbye!" finish
                link.send({"type": "bye"})
            for task in (mic, talk):
                task.cancel()
            await asyncio.gather(mic, talk, return_exceptions=True)
    except Exception as exc:  # noqa: BLE001 — tell the browser, then close
        print(f"[voice] session {thread_id} ended by an error: {type(exc).__name__}: {exc}")
        link.send({"type": "error", "code": type(exc).__name__, "message": str(exc)})
    finally:
        link.close()
        await asyncio.gather(sender, return_exceptions=True)
