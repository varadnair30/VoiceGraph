// Browser voice: mic -> /api/voice (WebSocket) -> the server's VoiceSession -> audio back.
// The Deepgram key stays on the server. Echo cancellation is the browser's
// (getUserMedia echoCancellation), so the mic hears the user, not VoiceGraph.

import type { StreamEvent } from "../api/types";

// Served as a plain file from public/: a bundled `?url` import gets inlined as
// a data: URL when small, and AudioWorklet modules can't be trusted to load from one.
const WORKLET_URL = "/mic-worklet.js";

export type VoiceEvent =
  | StreamEvent
  | { type: "user"; text: string }
  | { type: "note"; kind: "reask" | "assumed_no" | "goodbye"; text: string };

export type VoiceHandlers = {
  onReady: (threadId: string) => void;
  onCaption: (text: string, final: boolean) => void;
  onEvent: (event: VoiceEvent) => void;
  onEnd: (reason: string | null) => void; // null: ended normally (goodbye / stop)
};

const TTS_RATE = 24000;

export function voiceSocketUrl(threadId: string | null, bargeIn: boolean, location: Location = window.location): string {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const query = new URLSearchParams({ barge_in: String(bargeIn) });
  if (threadId) query.set("thread_id", threadId);
  return `${protocol}://${location.host}/api/voice?${query}`;
}

/** int16 little-endian PCM -> float samples for Web Audio. */
export function pcmToFloat(buffer: ArrayBuffer): Float32Array<ArrayBuffer> {
  const samples = new Int16Array(buffer);
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) out[i] = samples[i] / 0x8000;
  return out;
}

export class VoiceClient {
  private socket: WebSocket | null = null;
  private context: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private playing = new Set<AudioBufferSourceNode>();
  private nextStart = 0;
  private ended = false;

  constructor(private handlers: VoiceHandlers) {}

  async start(threadId: string | null, bargeIn: boolean): Promise<void> {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    this.context = new AudioContext();
    await this.context.audioWorklet.addModule(WORKLET_URL);
    const mic = this.context.createMediaStreamSource(this.stream);
    const worklet = new AudioWorkletNode(this.context, "mic-processor");
    mic.connect(worklet); // not connected to the speakers: no local echo

    const socket = new WebSocket(voiceSocketUrl(threadId, bargeIn));
    socket.binaryType = "arraybuffer";
    this.socket = socket;
    worklet.port.onmessage = (message) => {
      if (socket.readyState === WebSocket.OPEN) socket.send(message.data as ArrayBuffer);
    };
    socket.onmessage = (message) => {
      if (message.data instanceof ArrayBuffer) this.play(message.data);
      else this.handle(JSON.parse(message.data as string));
    };
    socket.onclose = () => this.finish(null);
    socket.onerror = () => this.finish("The voice connection failed. Is the server running?");
  }

  stop(): void {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify({ type: "stop" }));
    this.finish(null);
  }

  private handle(message: { type: string; [key: string]: unknown }) {
    switch (message.type) {
      case "ready":
        this.handlers.onReady(message.thread_id as string);
        break;
      case "transcript":
        this.handlers.onCaption(message.text as string, Boolean(message.final));
        break;
      case "event":
        this.handlers.onEvent(message.event as VoiceEvent);
        break;
      case "clear":
        this.silence();
        break;
      case "bye":
        // let "Goodbye!" finish playing, then hang up
        setTimeout(() => this.finish(null), Math.max(0, (this.nextStart - (this.context?.currentTime ?? 0)) * 1000));
        break;
      case "error":
        this.finish(String(message.message ?? "Voice error"));
        break;
    }
  }

  /** Queue TTS audio right after what's already playing — no gaps, no overlaps. */
  private play(buffer: ArrayBuffer) {
    const context = this.context;
    if (!context) return;
    const samples = pcmToFloat(buffer);
    const audio = context.createBuffer(1, samples.length, TTS_RATE);
    audio.copyToChannel(samples, 0);
    const source = context.createBufferSource();
    source.buffer = audio;
    source.connect(context.destination);
    this.nextStart = Math.max(context.currentTime + 0.02, this.nextStart);
    source.start(this.nextStart);
    this.nextStart += audio.duration;
    this.playing.add(source);
    source.onended = () => this.playing.delete(source);
  }

  /** Barge-in / correction: drop everything queued, at once. */
  private silence() {
    for (const source of this.playing) {
      try {
        source.stop();
      } catch {
        // already stopped
      }
    }
    this.playing.clear();
    this.nextStart = 0;
  }

  private finish(reason: string | null) {
    if (this.ended) return;
    this.ended = true;
    this.silence();
    this.stream?.getTracks().forEach((track) => track.stop());
    this.context?.close().catch(() => {});
    if (this.socket && this.socket.readyState <= WebSocket.OPEN) this.socket.close();
    this.handlers.onEnd(reason);
  }
}
