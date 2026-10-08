"""Stage 6 — talk to VoiceGraph: Deepgram Flux STT -> the graph -> Flux TTS.

Run from the repo root (DEEPGRAM_API_KEY in .env; headphones recommended):

    uv run python backend/scripts/voice.py                  # new conversation
    uv run python backend/scripts/voice.py --last           # resume the latest one (voice or chat)
    uv run python backend/scripts/voice.py --thread <id>
    uv run python backend/scripts/voice.py --mode streaming # speak while generating
    uv run python backend/scripts/voice.py --barge-in       # talk over it to interrupt (HEADPHONES)

Speak; Flux decides when you've finished (no button). Say "bye" (or Ctrl+C) to quit.

What happens per turn:
  - Flux STT's EndOfTurn starts the SAME graph chat.py and the API use
    (memory, clarify gate, both retry cycles, reflect, the web-search gate).
  - The first search says "Let me check your documents."; later turns get a
    short filler only if nothing has been said 3s after you stop
    (VOICE_FILLER_DELAY_MS); "Still looking." if it retries the search.
  - verified mode (default) speaks only answers reflect accepted; streaming
    speaks sentences as they're generated and corrects itself aloud if needed.
  - Off-topic questions end in a SPOKEN web-search proposal — answer yes or
    no. "Search the web for ..." in the question itself skips the proposal
    (your documents are still searched first).
  - Speech recognition is told your documents' names and acronyms
    (keyterms; VOICE_KEYTERMS adds your own), so "NTC" isn't heard as "MTC".
  - A [latency] line shows time to first sound and to the answer, measured
    from the moment Flux decided you'd finished speaking.

Half-duplex by default: the mic is muted while VoiceGraph speaks (plus a
short tail), so without headphones it doesn't hear itself. --barge-in keeps
the mic open and stops playback when you start talking — headphones only.
"""

from dotenv import load_dotenv

load_dotenv()  # before app imports, so LangSmith env vars apply

import warnings

# LangGraph's "messages" stream re-serializes structured-output LLM replies
# (grader/critic verdicts) and pydantic warns about the `parsed` field. The
# values are correct; the warning is noise on a live voice/console session.
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

import argparse
import asyncio
import sys
import time
import uuid

from langgraph.checkpoint.base import BaseCheckpointSaver

from app.api.server import production_runtime
from app.config import settings
from app.memory import event_loop_factory, open_async_checkpointer
from app.voice.audio import Microphone, Speaker
from app.voice.deepgram import FluxSTT, FluxTTS
from app.voice.keyterms import extract_keyterms, merge_keyterms
from app.voice.output import FluxVoice, load_fillers, warm_up
from app.voice.session import VoiceSession

ECHO_TAIL_S = 0.3  # keep the mic muted this long after playback, for room echo


async def pump_microphone(mic: Microphone, stt: FluxSTT, voice: FluxVoice, speaker: Speaker, barge_in: bool):
    """Mic -> Flux. Half-duplex sends SILENCE while we speak (rather than
    nothing), so Flux's stream stays alive and its clock keeps running."""
    async for chunk in mic.chunks():
        muted = not barge_in and (voice.speaking or time.monotonic() - speaker.last_audio_at < ECHO_TAIL_S)
        await stt.send_audio(mic.silence() if muted else chunk)


async def latest_thread(saver: BaseCheckpointSaver) -> str | None:
    async for checkpoint in saver.alist(None, limit=1):
        return checkpoint.config["configurable"]["thread_id"]
    return None


async def main(args: argparse.Namespace) -> None:
    if not settings.deepgram_api_key:
        sys.exit("DEEPGRAM_API_KEY is not set in .env")
    mode = args.mode or settings.voice_speak_mode
    barge_in = args.barge_in or settings.voice_barge_in
    key = settings.deepgram_api_key

    async with open_async_checkpointer() as saver:
        runtime = production_runtime(saver)  # same graph + data/ sync + web gate as the API
        from_docs = extract_keyterms(runtime.chunk_texts()) if settings.voice_keyterms_from_docs else []
        keyterms = merge_keyterms(settings.voice_keyterms, from_docs)
        if keyterms:
            shown = ", ".join(keyterms[:12]) + (f" (+{len(keyterms) - 12} more)" if len(keyterms) > 12 else "")
            print(f"[voice] listening for: {shown}")
        thread_id = args.thread or (args.last and await latest_thread(saver)) or uuid.uuid4().hex[:8]

        async with FluxTTS(key, model=settings.voice_tts_model) as tts:
            print(f"[voice] preparing ({settings.voice_tts_model}, {mode} mode, barge-in {'on' if barge_in else 'off'})...")
            if barge_in:
                print("[voice] barge-in ON — use HEADPHONES. On speakers the mic hears my voice; the echo guard "
                      "drops what it recognises, but turn detection can still be confused.")
            fillers = await load_fillers(tts, settings.voice_tts_model, settings.voice_fillers_dir)
            print(f"[voice] models warmed up in {await warm_up():.1f}s")
            with Speaker(sample_rate=tts.sample_rate) as speaker:
                voice = FluxVoice(tts, speaker, fillers)
                session = VoiceSession(
                    runtime.graph, voice, thread_id=thread_id, speak_mode=mode, barge_in=barge_in,
                    filler_delay_s=settings.voice_filler_delay_ms / 1000, before_turn=runtime.before_run,
                )
                async with FluxSTT(
                    key, model=settings.voice_stt_model, eot_threshold=settings.voice_eot_threshold,
                    eot_timeout_ms=settings.voice_eot_timeout_ms, keyterms=keyterms,
                ) as stt, Microphone() as mic:
                    pump = asyncio.create_task(pump_microphone(mic, stt, voice, speaker, barge_in))
                    print(f"[memory] thread {thread_id}")
                    await session.start()
                    print("[voice] listening — speak (Ctrl+C to quit)")
                    try:
                        await session.run(stt.events())
                    finally:
                        pump.cancel()
                        print(f"\n[memory] resume with: uv run python backend/scripts/voice.py --thread {thread_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Talk to VoiceGraph")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--thread", help="resume the conversation with this thread id")
    resume.add_argument("--last", action="store_true", help="resume the most recent conversation")
    parser.add_argument("--mode", choices=["verified", "streaming"], help="override VOICE_SPEAK_MODE")
    parser.add_argument("--barge-in", action="store_true", help="talk over VoiceGraph to interrupt (headphones!)")
    try:
        asyncio.run(main(parser.parse_args()), loop_factory=event_loop_factory())
    except KeyboardInterrupt:
        print("\n[voice] bye")
