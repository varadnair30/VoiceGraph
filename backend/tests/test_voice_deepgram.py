"""Stage 6 tests — the Flux STT/TTS clients against a local fake Deepgram.

A real WebSocket server on 127.0.0.1 plays Deepgram's side of the documented
protocol, so these exercise the actual client code — auth header, URLs,
message order, interrupt, errors — without network or credit.
"""

import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from websockets.asyncio.server import serve

from app.voice.deepgram import FluxError, FluxSTT, FluxTTS, parse_stt_message, stt_url, tts_url

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def fake_deepgram(handler):
    seen = {"headers": [], "paths": [], "received": []}

    async def wrapped(ws):
        seen["headers"].append(ws.request.headers.get("Authorization"))
        seen["paths"].append(ws.request.path)
        await handler(ws, seen)

    async with serve(wrapped, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        yield f"ws://127.0.0.1:{port}", seen


def turn(event, transcript="", index=0):
    return json.dumps({"type": "TurnInfo", "event": event, "transcript": transcript, "turn_index": index})


def test_urls_carry_the_documented_parameters():
    assert stt_url("flux-general-en", 16000, 0.7, 5000) == (
        "wss://api.deepgram.com/v2/listen?model=flux-general-en&encoding=linear16"
        "&sample_rate=16000&eot_threshold=0.7&eot_timeout_ms=5000"
    )
    with_terms = stt_url("flux-general-en", 16000, 0.7, 5000, keyterms=["NTC", "Asha Rao"])
    assert with_terms.endswith("&keyterm=NTC&keyterm=Asha+Rao")  # repeated, one per term
    assert tts_url("flux-meena-en", 24000) == (
        "wss://api.deepgram.com/v2/speak?model=flux-meena-en&encoding=linear16&sample_rate=24000"
    )


def test_stt_messages_are_parsed_and_errors_raised():
    event = parse_stt_message(turn("EndOfTurn", " what is a checkpointer? ", 2), at=5.0)
    assert (event.kind, event.transcript, event.turn_index, event.at) == ("EndOfTurn", "what is a checkpointer?", 2, 5.0)
    assert parse_stt_message(json.dumps({"type": "Connected"})) is None
    with pytest.raises(FluxError, match="bad audio"):
        parse_stt_message(json.dumps({"type": "Error", "code": "X", "description": "bad audio"}))


async def test_stt_streams_audio_up_and_turn_events_down():
    async def deepgram(ws, seen):
        await ws.send(json.dumps({"type": "Connected"}))
        seen["received"].append(await ws.recv())  # first audio frame
        for message in (turn("StartOfTurn"), turn("Update", "what is"), turn("EndOfTurn", "what is a node?")):
            await ws.send(message)
        seen["received"].append(await ws.recv())  # CloseStream
        await ws.close()

    async with fake_deepgram(deepgram) as (url, seen):
        async with FluxSTT("dg-key", base_url=url) as stt:
            await stt.send_audio(b"\x00\x01" * 1280)  # one 80 ms frame
            events = []
            async for event in stt.events():
                events.append(event)
                if event.kind == "EndOfTurn":
                    break

    assert seen["headers"] == ["Token dg-key"]
    assert seen["paths"][0].startswith("/v2/listen?model=flux-general-en")
    assert [e.kind for e in events] == ["StartOfTurn", "Update", "EndOfTurn"]
    assert events[-1].transcript == "what is a node?"
    assert seen["received"][0] == b"\x00\x01" * 1280
    assert json.loads(seen["received"][1]) == {"type": "CloseStream"}


async def tts_server(ws, seen):
    """Answers every Speak+Flush with SpeechStarted, two frames, Flushed,
    SpeechMetadata — unless the text asks for an interrupt or an error."""
    async for raw in ws:
        message = json.loads(raw)
        seen["received"].append(message)
        if message["type"] == "Speak":
            text = message["text"]
            if text == "error please":
                await ws.send(json.dumps({"type": "Error", "code": "BAD", "description": "nope"}))
        elif message["type"] == "Flush" and text == "long answer":
            await ws.send(json.dumps({"type": "SpeechStarted", "speech_id": "s1"}))
            await ws.send(b"frame-1")
            interrupt = json.loads(await ws.recv())  # the client barges in
            seen["received"].append(interrupt)
            await ws.send(json.dumps({
                "type": "SpeechInterrupted", "audio_played_ms": 1200,
                "text_spoken": "long", "text_remaining": " answer",
            }))
        elif message["type"] == "Flush" and text != "error please":
            await ws.send(json.dumps({"type": "SpeechStarted", "speech_id": "s1"}))
            await ws.send(b"frame-1")
            await ws.send(b"frame-2")
            await ws.send(json.dumps({"type": "Flushed", "speech_id": "s1"}))
            await ws.send(json.dumps({"type": "SpeechMetadata", "speech_id": "s1", "audio_duration_ms": 900}))
        elif message["type"] == "Close":
            await ws.close()


async def test_tts_speaks_one_utterance_after_another():
    async with fake_deepgram(tts_server) as (url, seen):
        async with FluxTTS("dg-key", base_url=url) as tts:
            first = [frame async for frame in tts.synthesize("Hello there.")]
            second = [frame async for frame in tts.synthesize("Second sentence.")]

    assert first == second == [b"frame-1", b"frame-2"]
    assert seen["paths"][0].startswith("/v2/speak?model=flux-meena-en")
    speaks = [m for m in seen["received"] if m["type"] in ("Speak", "Flush")]
    assert speaks == [
        {"type": "Speak", "text": "Hello there."}, {"type": "Flush"},
        {"type": "Speak", "text": "Second sentence."}, {"type": "Flush"},
    ]


async def test_tts_interrupt_ends_the_utterance_and_reports_what_was_heard():
    async with fake_deepgram(tts_server) as (url, seen):
        async with FluxTTS("dg-key", base_url=url) as tts:
            frames = []
            async for frame in tts.synthesize("long answer"):
                frames.append(frame)
                await tts.interrupt(played_ms=1200)  # barge-in after the first frame

    assert frames == [b"frame-1"]
    assert {"type": "Interrupt", "playback_offset": {"type": "time_ms", "value": 1200}} in seen["received"]
    assert tts.last_interrupt["text_spoken"] == "long"


async def test_tts_errors_surface():
    async with fake_deepgram(tts_server) as (url, _):
        async with FluxTTS("dg-key", base_url=url) as tts:
            with pytest.raises(FluxError, match="nope"):
                async for _ in tts.synthesize("error please"):
                    pass


async def test_tts_reconnects_after_the_server_drops_an_idle_connection():
    connections = []

    async def drops_first(ws, seen):
        connections.append(ws)
        if len(connections) == 1:
            await ws.close()  # e.g. an idle timeout before the first utterance
            return
        await tts_server(ws, seen)

    async with fake_deepgram(drops_first) as (url, _):
        async with FluxTTS("dg-key", base_url=url) as tts:
            await asyncio.sleep(0.05)  # let the drop happen
            frames = [frame async for frame in tts.synthesize("After a drop.")]

    assert frames == [b"frame-1", b"frame-2"] and len(connections) == 2
