"""The production Voice: Flux TTS -> Speaker, plus filler clips and warm-up.

FluxVoice.say() streams a sentence's audio frames into the speaker as they
arrive (playback starts on the first frame, not when synthesis finishes) and
returns once it has been HEARD. stop() is barge-in: the speaker's buffer is
cleared instantly and Flux TTS is told to Interrupt, with how much was
actually played so its SpeechInterrupted can report what the user heard.

Fillers are synthesized ONCE per voice and phrase, cached as raw PCM under
settings.voice_fillers_dir, and played straight from memory — no TTS round
trip in the moment they're needed.

warm_up_models(): the Stage 5 timings showed the FIRST request after start
paying ~6s extra in grade_documents alone (connection setup for 4 parallel
grading calls). LangChain's OpenAI clients share one connection pool, so a
few tiny calls at startup — 4 parallel grader calls, one generation call, one
embedding — pay that before the user speaks instead of during their first
answer.
"""

import asyncio
import hashlib
import time
from pathlib import Path

from app.voice.audio import Speaker
from app.voice.deepgram import FluxTTS
from app.voice.session import FILLERS, Spoken


class FluxVoice:
    def __init__(self, tts: FluxTTS, speaker: Speaker, fillers: dict[str, bytes]):
        self.tts = tts
        self.speaker = speaker
        self.fillers = fillers
        self._speaking = False
        self._stopped = False

    @property
    def speaking(self) -> bool:
        return self._speaking or self.speaker.busy

    async def say(self, text: str) -> Spoken:
        self._speaking, self._stopped = True, False
        self.speaker.start_utterance()
        first = None
        try:
            async for frame in self.tts.synthesize(text):
                if self._stopped:
                    continue  # interrupted: drain until Flux confirms
                if first is None:
                    first = time.monotonic()
                self.speaker.write(frame)
            if not self._stopped:
                await self.speaker.drained()
        finally:
            self._speaking = False
        return Spoken(first, not self._stopped)

    async def play_filler(self, key: str) -> Spoken:
        self._speaking, self._stopped = True, False
        try:
            first = time.monotonic()
            self.speaker.write(self.fillers[key])
            await self.speaker.drained()
        finally:
            self._speaking = False
        return Spoken(first, not self._stopped)

    async def stop(self) -> None:
        self._stopped = True
        played = self.speaker.played_ms
        self.speaker.clear()
        await self.tts.interrupt(played)


async def load_fillers(tts: FluxTTS, model: str, cache_dir: str | Path) -> dict[str, bytes]:
    folder = Path(cache_dir) / model
    folder.mkdir(parents=True, exist_ok=True)
    clips = {}
    for key, phrase in FILLERS.items():
        path = folder / f"{key}-{hashlib.sha256(phrase.encode()).hexdigest()[:8]}.pcm"
        if not path.exists():
            path.write_bytes(b"".join([frame async for frame in tts.synthesize(phrase)]))
        clips[key] = path.read_bytes()
    return clips


def warm_up_models() -> float:
    """Open the shared OpenAI connections before the first question. Returns seconds taken."""
    from langchain_openai import OpenAIEmbeddings

    from app.config import settings
    from app.llm import chat_model

    started = time.monotonic()
    # No max_tokens=1: gpt-6-luna answers that with an error. The reply is a word or two anyway.
    chat_model(settings.grader_model).batch(["ok"] * 4)  # the grading node runs 4 calls in parallel
    chat_model(settings.generation_model).invoke("ok")
    OpenAIEmbeddings(model=settings.embedding_model).embed_query("warm up")
    return time.monotonic() - started


async def warm_up() -> float:
    return await asyncio.to_thread(warm_up_models)
