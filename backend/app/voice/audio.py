"""Microphone and speaker — thin wrappers over sounddevice (PortAudio).

Microphone: 16 kHz mono linear16, delivered in 80 ms chunks (what Flux STT
recommends) through an asyncio queue — the PortAudio callback runs on its own
thread, so chunks cross into the event loop via call_soon_threadsafe.

Speaker: 24 kHz mono linear16. TTS frames are appended to a buffer the
PortAudio callback drains; `clear()` empties it instantly (barge-in), and
`played_ms` says how much of the current utterance actually reached the ear
— what Flux's Interrupt needs to report text_spoken accurately.

sounddevice is imported only when a stream is opened: importing it starts the
machine's audio system, which fails where there is none (CI, a server), and the
browser voice server uses this module's types without ever opening a device.

Hardware isn't unit-tested; everything that decides WHAT to say and WHEN is
in session.py, which is tested with fakes.
"""

import asyncio
import threading
import time
from collections.abc import AsyncIterator

BYTES_PER_SAMPLE = 2  # int16


class Microphone:
    def __init__(self, sample_rate: int = 16000, chunk_ms: int = 80, device=None):
        self.sample_rate = sample_rate
        self.frames = sample_rate * chunk_ms // 1000
        self.device = device
        self._queue: asyncio.Queue = asyncio.Queue()
        self._stream = None

    async def __aenter__(self):
        import sounddevice as sd

        loop = asyncio.get_running_loop()

        def callback(indata, frames, time_info, status):
            loop.call_soon_threadsafe(self._queue.put_nowait, bytes(indata))

        self._stream = sd.RawInputStream(
            samplerate=self.sample_rate, channels=1, dtype="int16",
            blocksize=self.frames, device=self.device, callback=callback,
        )
        self._stream.start()
        return self

    async def __aexit__(self, *exc):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()

    async def chunks(self) -> AsyncIterator[bytes]:
        while True:
            yield await self._queue.get()

    def silence(self) -> bytes:
        return bytes(self.frames * BYTES_PER_SAMPLE)


class Speaker:
    def __init__(self, sample_rate: int = 24000, device=None):
        self.sample_rate = sample_rate
        self.device = device
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._played_bytes = 0
        self._stream = None
        self.last_audio_at = 0.0  # monotonic time the speaker last produced sound

    def __enter__(self):
        import sounddevice as sd

        def callback(outdata, frames, time_info, status):
            wanted = frames * BYTES_PER_SAMPLE
            with self._lock:
                chunk = bytes(self._buffer[:wanted])
                del self._buffer[:wanted]
                self._played_bytes += len(chunk)
            if chunk:
                self.last_audio_at = time.monotonic()
            outdata[: len(chunk)] = chunk
            outdata[len(chunk):] = bytes(wanted - len(chunk))

        self._stream = sd.RawOutputStream(
            samplerate=self.sample_rate, channels=1, dtype="int16", device=self.device, callback=callback,
        )
        self._stream.start()
        return self

    def __exit__(self, *exc):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()

    def write(self, pcm: bytes) -> None:
        with self._lock:
            self._buffer.extend(pcm)

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()

    @property
    def busy(self) -> bool:
        with self._lock:
            return bool(self._buffer)

    def start_utterance(self) -> None:
        with self._lock:
            self._played_bytes = 0

    @property
    def played_ms(self) -> int:
        with self._lock:
            return self._played_bytes * 1000 // (self.sample_rate * BYTES_PER_SAMPLE)

    async def drained(self) -> None:
        while self.busy:
            await asyncio.sleep(0.02)
