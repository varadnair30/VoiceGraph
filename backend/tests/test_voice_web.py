"""Stage 7 tests — browser voice over WS /voice, fully offline.

The real app and the REAL VoiceSession run over a WebSocket (Starlette's
TestClient); only Deepgram is faked: FakeSTT turns the browser's audio into
scripted turns, FakeTTS returns a few frames of silence per sentence.
"""

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.api.server import AppRuntime, create_app
from app.graph.build import build_graph
from app.graph.nodes.contextualize_question import Contextualized
from app.graph.nodes.reflect import Reflection
from app.voice.deepgram import TurnEvent
from app.voice.session import FILLERS, GOODBYE
from app.voice.web import Link, WebSpeaker, WebVoiceConfig

DOCS = [Document(page_content="Canberra is the capital.", metadata={"source": "au.md"})]
FRAME = b"\x00\x00" * 480  # 20 ms at 24 kHz


class FakeTTS:
    sample_rate = 24000

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def synthesize(self, text):
        for _ in range(2):
            yield FRAME

    async def interrupt(self, played_ms=None):
        pass


class FakeSTT:
    """Each spoken line becomes a turn once `after` audio chunks have arrived."""

    def __init__(self, script):
        self.script = list(script)  # [(after_chunks, transcript)]
        self.received = 0
        self.queue: asyncio.Queue = asyncio.Queue()
        self.keyterms = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def send_audio(self, chunk: bytes):
        self.received += 1
        while self.script and self.script[0][0] <= self.received:
            _, text = self.script.pop(0)
            now = time.monotonic()
            self.queue.put_nowait(TurnEvent("StartOfTurn", "", 0, now))
            self.queue.put_nowait(TurnEvent("Update", text, 0, now))
            self.queue.put_nowait(TurnEvent("EndOfTurn", text, 0, now))

    async def events(self):
        while (event := await self.queue.get()) is not None:
            yield event

    async def close(self):
        self.queue.put_nowait(None)


def make_app(tmp_path, stt: FakeSTT | None, keyterms=("Canberra",)):
    async def fillers(tts):
        return {key: FRAME for key in FILLERS}

    def build(checkpointer):
        graph = build_graph(
            model=GenericFakeChatModel(messages=iter([AIMessage(content=f"Answer {i} [1].") for i in range(1, 9)])),
            grader_model=GenericFakeChatModel(messages=iter([])),
            retriever=type("R", (), {"invoke": lambda self, q: list(DOCS)})(),
            grader=lambda question, query, doc: True,
            contextualizer=lambda question, history: Contextualized(next_step="search", question=question),
            critic=lambda question, documents, answer: Reflection(critique="", grounded=True),
            checkpointer=checkpointer,
        )
        voice = None
        if stt is not None:
            def make_stt(terms):
                stt.keyterms = terms
                return stt

            voice = WebVoiceConfig(stt=make_stt, tts=FakeTTS, fillers=fillers, keyterms=lambda: list(keyterms),
                                   filler_delay_s=5.0)
        return AppRuntime(graph, voice=voice)

    return create_app(build, tmp_path / "db")


def receive_until(ws, predicate, limit=400):
    """Collect messages until predicate(json message) is true; returns (json messages, audio frames)."""
    messages, audio = [], 0
    for _ in range(limit):
        message = ws.receive()
        if message.get("bytes") is not None:
            audio += 1
            continue
        data = json.loads(message["text"])
        messages.append(data)
        if predicate(data):
            return messages, audio
    raise AssertionError(f"never saw the expected message in {messages}")


def events_of(messages):
    return [m["event"] for m in messages if m["type"] == "event"]


def test_a_spoken_question_is_answered_in_audio_with_the_typed_chat_events(tmp_path):
    stt = FakeSTT([(1, "what is the capital?")])
    with TestClient(make_app(tmp_path, stt)) as client, client.websocket_connect("/voice?thread_id=t1") as ws:
        ready = json.loads(ws.receive()["text"])
        ws.send_bytes(b"\x00\x00" * 1280)  # 80 ms of "speech"
        messages, audio = receive_until(ws, lambda m: m["type"] == "event" and m["event"]["type"] == "final")
        while audio < 3:  # verified mode speaks AFTER `final`: the answer's 2 frames follow the filler
            assert ws.receive().get("bytes") is not None
            audio += 1
        ws.send_text(json.dumps({"type": "stop"}))

    assert ready == {"type": "ready", "thread_id": "t1", "keyterms": 1}
    assert stt.keyterms == ["Canberra"] and stt.received >= 1  # the mic audio reached Flux
    assert {"type": "transcript", "text": "what is the capital?", "final": True} in messages
    events = events_of(messages)
    assert events[0] == {"type": "user", "text": "what is the capital?"}
    assert [e["node"] for e in events if e["type"] == "node"][:2] == ["contextualize_question", "retrieve"]
    assert events[-1]["answer"] == "Answer 1 [1]."
    assert audio == 3  # the filler and the spoken answer came back as PCM


def test_goodbye_ends_the_session(tmp_path):
    stt = FakeSTT([(1, "Okay. Bye.")])
    with TestClient(make_app(tmp_path, stt)) as client, client.websocket_connect("/voice") as ws:
        ws.receive()  # ready
        ws.send_bytes(b"\x00\x00" * 1280)
        messages, _ = receive_until(ws, lambda m: m["type"] == "bye")

    assert {"type": "note", "kind": "goodbye", "text": GOODBYE} in events_of(messages)


def test_pages_from_other_sites_cannot_open_the_voice_socket(tmp_path):
    """WebSockets aren't covered by CORS: without this check any website could
    use the server's Deepgram/OpenAI keys and read your documents by voice."""
    with TestClient(make_app(tmp_path, FakeSTT([]))) as client:
        with pytest.raises(WebSocketDisconnect) as refused:
            with client.websocket_connect("/voice", headers={"origin": "https://evil.example"}) as ws:
                ws.receive()
        with client.websocket_connect("/voice", headers={"origin": "http://localhost:5173"}) as ws:
            assert json.loads(ws.receive()["text"])["type"] == "ready"
            ws.send_text(json.dumps({"type": "stop"}))

    assert refused.value.code == 1008


def test_without_a_deepgram_key_voice_says_so(tmp_path):
    with TestClient(make_app(tmp_path, None)) as client, client.websocket_connect("/voice") as ws:
        message = json.loads(ws.receive()["text"])
        assert client.get("/health").json() == {"status": "ok", "voice": False}

    assert message["code"] == "voice_unavailable"


def test_a_typed_question_on_a_thread_held_by_voice_is_refused(tmp_path):
    with TestClient(make_app(tmp_path, FakeSTT([]))) as client, client.websocket_connect("/voice?thread_id=t9") as ws:
        ws.receive()  # ready: the voice session holds t9
        typed = client.post("/chat", json={"question": "q", "thread_id": "t9"})
        ws.send_text(json.dumps({"type": "stop"}))

    assert typed.status_code == 409 and typed.json()["detail"]["code"] == "thread_busy"


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_web_speaker_estimates_playback_from_the_audio_sent():
    clock, link = Clock(), Link()
    speaker = WebSpeaker(link, sample_rate=24000, clock=clock)
    speaker.start_utterance()
    speaker.write(b"\x00\x00" * 24000)  # 1 s of audio
    assert speaker.busy and speaker.played_ms == 0

    clock.now += 0.65  # 0.15 s network margin + 0.5 s played
    assert speaker.played_ms == 500 and speaker.busy
    speaker.clear()  # barge-in: the browser drops what's queued
    assert not speaker.busy
    assert link.queue.get_nowait() == b"\x00\x00" * 24000
    assert link.queue.get_nowait() == {"type": "clear"}


def test_the_server_loads_without_audio_hardware():
    """CI (Ubuntu 26.04): importing sounddevice opens the machine's audio system
    and fails without a sound server — the web server must never import it."""
    code = "import sys; sys.modules['sounddevice'] = None; import app.api.server, app.voice.output"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
