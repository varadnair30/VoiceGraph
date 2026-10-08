import { useCallback, useEffect, useRef, useState } from "react";
import { API } from "../api/client";
import { VoiceClient, type VoiceEvent } from "./voiceClient";

export type VoiceState = "unavailable" | "off" | "connecting" | "listening";

const BARGE_IN = "voicegraph:barge-in";

function savedBargeIn(): boolean {
  try {
    return localStorage.getItem(BARGE_IN) === "1";
  } catch {
    return false;
  }
}

type Options = {
  threadId: string | null;
  onThread: (threadId: string) => void;
  onEvent: (event: VoiceEvent) => void;
  onEnd: (reason: string | null) => void;
};

/** Voice mode for the page: one VoiceClient while listening. */
export function useVoice({ threadId, onThread, onEvent, onEnd }: Options) {
  const [state, setState] = useState<VoiceState>("off");
  const [caption, setCaption] = useState("");
  const [bargeIn, setBargeIn] = useState(savedBargeIn);
  const client = useRef<VoiceClient | null>(null);
  const handlers = useRef({ onThread, onEvent, onEnd });
  handlers.current = { onThread, onEvent, onEnd };

  // The server says whether it has a Deepgram key (GET /health -> voice).
  useEffect(() => {
    const supported = typeof window !== "undefined" && "AudioWorkletNode" in window && !!navigator.mediaDevices;
    fetch(`${API}/health`)
      .then((r) => r.json())
      .then((health) => setState((s) => (s === "off" && (!health.voice || !supported) ? "unavailable" : s)))
      .catch(() => {});
    return () => client.current?.stop();
  }, []);

  const start = useCallback(async () => {
    if (client.current) return;
    setState("connecting");
    setCaption("");
    const voice = new VoiceClient({
      onReady: (id) => {
        setState("listening");
        handlers.current.onThread(id);
      },
      onCaption: (text, final) => setCaption(final ? "" : text),
      onEvent: (event) => handlers.current.onEvent(event),
      onEnd: (reason) => {
        client.current = null;
        setState("off");
        setCaption("");
        handlers.current.onEnd(reason);
      },
    });
    client.current = voice;
    try {
      await voice.start(threadId, bargeIn);
    } catch (error) {
      client.current = null;
      setState("off");
      const denied = error instanceof DOMException && error.name === "NotAllowedError";
      handlers.current.onEnd(denied ? "Microphone access was blocked. Allow it in the browser to talk." : String(error));
    }
  }, [threadId, bargeIn]);

  const stop = useCallback(() => client.current?.stop(), []);

  const toggleBargeIn = useCallback((value: boolean) => {
    setBargeIn(value);
    try {
      localStorage.setItem(BARGE_IN, value ? "1" : "0");
    } catch {
      // not remembered — fine
    }
  }, []);

  return { state, caption, bargeIn, start, stop, toggleBargeIn };
}
