"""Stage 6 — voice: Deepgram Flux STT/TTS around the unchanged graph.

  text.py      speakable answers, sentence splitting, spoken yes/no
  deepgram.py  Flux STT (/v2/listen) and Flux TTS (/v2/speak) WebSocket clients
  audio.py     microphone and speaker (sounddevice)
  session.py   VoiceSession: what to say and when (modes, fillers, gate, barge-in, latency)
  output.py    the production Voice (TTS -> speaker), filler clips, warm-up
"""
