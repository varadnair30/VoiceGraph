"""Deepgram Flux clients — raw WebSockets, no SDK, no voice-platform middleman.

FLUX STT  wss://api.deepgram.com/v2/listen?model=flux-general-en&encoding=linear16&sample_rate=16000
  up:   binary linear16 audio, ~80 ms per frame (2,560 bytes at 16 kHz — Deepgram's
        recommendation); {"type": "CloseStream"} to finish
  down: {"type": "TurnInfo", "event": StartOfTurn | Update | EagerEndOfTurn |
        TurnResumed | EndOfTurn, "transcript", "turn_index", ...}, Connected, Error
  Turn-taking is IN the model: EndOfTurn fires when Flux is confident the
  speaker finished (eot_threshold, default 0.7), or after eot_timeout_ms of
  silence. That's what starts the graph — no hand-rolled silence detection.
  keyterm=... (repeated, up to 100) biases recognition toward the user's own
  vocabulary: names, acronyms, product names (see keyterms.py).
  flux-general-en handles English in any accent (Indian English included);
  language hints exist only for the multilingual model.

FLUX TTS  wss://api.deepgram.com/v2/speak?model=flux-meena-en&encoding=linear16&sample_rate=24000
  up:   {"type": "Speak", "text"} (several append to one turn), {"type": "Flush"}
        ends the turn, {"type": "Interrupt", "playback_offset": {...}} cancels it,
        {"type": "Close"}
  down: SpeechStarted, binary audio frames, Flushed, then SpeechMetadata (all
        audio sent) — or SpeechInterrupted {audio_played_ms, text_spoken,
        text_remaining} after an Interrupt; Warning / Error {code, description}
  One background reader routes server messages, so an Interrupt (barge-in)
  can be sent while `synthesize` is still receiving audio; the interrupted
  utterance ends on SpeechInterrupted, which says exactly what was heard.

Auth for both: "Authorization: Token <DEEPGRAM_API_KEY>".
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from urllib.parse import urlencode

from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

DEEPGRAM_WSS = "wss://api.deepgram.com"


class FluxError(RuntimeError):
    """A Deepgram Error message, or a connection that failed."""


def stt_url(model: str, sample_rate: int, eot_threshold: float, eot_timeout_ms: int,
            base: str = DEEPGRAM_WSS, keyterms: list[str] = ()) -> str:
    query = urlencode([
        ("model", model), ("encoding", "linear16"), ("sample_rate", sample_rate),
        ("eot_threshold", eot_threshold), ("eot_timeout_ms", eot_timeout_ms),
        *(("keyterm", term) for term in keyterms),
    ])
    return f"{base}/v2/listen?{query}"


def tts_url(model: str, sample_rate: int, base: str = DEEPGRAM_WSS) -> str:
    query = urlencode({"model": model, "encoding": "linear16", "sample_rate": sample_rate})
    return f"{base}/v2/speak?{query}"


@dataclass(frozen=True)
class TurnEvent:
    kind: str  # StartOfTurn | Update | EagerEndOfTurn | TurnResumed | EndOfTurn
    transcript: str
    turn_index: int
    at: float  # time.monotonic() when it arrived — the latency clock starts here


def parse_stt_message(raw: str, at: float | None = None) -> TurnEvent | None:
    """TurnInfo -> TurnEvent; Error -> FluxError; anything else -> None."""
    message = json.loads(raw)
    kind = message.get("type")
    if kind == "Error":
        raise FluxError(f"Flux STT error {message.get('code')}: {message.get('description')}")
    if kind != "TurnInfo":
        return None
    return TurnEvent(
        kind=message.get("event", ""),
        transcript=(message.get("transcript") or "").strip(),
        turn_index=int(message.get("turn_index") or 0),
        at=time.monotonic() if at is None else at,
    )


def _auth(api_key: str) -> dict:
    return {"Authorization": f"Token {api_key}"}


class FluxSTT:
    def __init__(self, api_key: str, *, model: str = "flux-general-en", sample_rate: int = 16000,
                 eot_threshold: float = 0.7, eot_timeout_ms: int = 5000, base_url: str = DEEPGRAM_WSS,
                 keyterms: list[str] = ()):
        self.url = stt_url(model, sample_rate, eot_threshold, eot_timeout_ms, base_url, keyterms)
        self.api_key = api_key
        self.ws = None

    async def __aenter__(self):
        self.ws = await ws_connect(self.url, additional_headers=_auth(self.api_key))
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def send_audio(self, chunk: bytes) -> None:
        await self.ws.send(chunk)

    async def events(self) -> AsyncIterator[TurnEvent]:
        try:
            async for raw in self.ws:
                if isinstance(raw, str):
                    event = parse_stt_message(raw)
                    if event is not None:
                        yield event
        except ConnectionClosed:
            return

    async def close(self) -> None:
        if self.ws is None:
            return
        try:
            await self.ws.send(json.dumps({"type": "CloseStream"}))
        except ConnectionClosed:
            pass
        await self.ws.close()


class FluxTTS:
    _END = {"SpeechMetadata", "SpeechInterrupted", "Error"}

    def __init__(self, api_key: str, *, model: str = "flux-meena-en", sample_rate: int = 24000,
                 base_url: str = DEEPGRAM_WSS):
        self.url = tts_url(model, sample_rate, base_url)
        self.api_key = api_key
        self.sample_rate = sample_rate
        self.ws = None
        self.last_interrupt: dict | None = None
        self._inbox: asyncio.Queue = asyncio.Queue()
        self._reader: asyncio.Task | None = None
        self._lock = asyncio.Lock()  # one utterance at a time
        self._active = False

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def connect(self) -> None:
        self.ws = await ws_connect(self.url, additional_headers=_auth(self.api_key))
        self._inbox = asyncio.Queue()
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        try:
            async for raw in self.ws:
                if isinstance(raw, bytes):
                    self._inbox.put_nowait(raw)
                    continue
                message = json.loads(raw)
                if message.get("type") in self._END:
                    self._inbox.put_nowait(message)
        except ConnectionClosed:
            pass
        self._inbox.put_nowait({"type": "Closed"})

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        """Audio for `text`, frame by frame, until the server reports the
        utterance complete (or interrupted)."""
        async with self._lock:
            if self.ws is None or self._reader is None or self._reader.done():
                await self.connect()  # idle connections can be closed server-side
            self.last_interrupt = None
            self._active = True
            try:
                await self.ws.send(json.dumps({"type": "Speak", "text": text}))
                await self.ws.send(json.dumps({"type": "Flush"}))
                while True:
                    item = await self._inbox.get()
                    if isinstance(item, bytes):
                        yield item
                        continue
                    kind = item.get("type")
                    if kind == "SpeechInterrupted":
                        self.last_interrupt = item
                        return
                    if kind == "Error":
                        raise FluxError(f"Flux TTS error {item.get('code')}: {item.get('description')}")
                    if kind == "Closed":
                        raise FluxError("Flux TTS connection closed mid-utterance")
                    return  # SpeechMetadata: every frame has arrived
            finally:
                self._active = False

    async def interrupt(self, played_ms: int | None = None) -> None:
        """Barge-in: stop generating the current utterance. `synthesize`
        ends when SpeechInterrupted arrives (see `last_interrupt`)."""
        if not self._active or self.ws is None:
            return
        message: dict = {"type": "Interrupt"}
        if played_ms is not None:
            message["playback_offset"] = {"type": "time_ms", "value": int(played_ms)}
        try:
            await self.ws.send(json.dumps(message))
        except ConnectionClosed:
            pass

    async def close(self) -> None:
        if self.ws is None:
            return
        try:
            await self.ws.send(json.dumps({"type": "Close"}))
        except ConnectionClosed:
            pass
        await self.ws.close()
        if self._reader is not None:
            await asyncio.gather(self._reader, return_exceptions=True)
