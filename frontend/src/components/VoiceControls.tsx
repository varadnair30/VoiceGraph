import type { VoiceState } from "../voice/useVoice";

export function MicButton({ state, onStart, onStop }: { state: VoiceState; onStart: () => void; onStop: () => void }) {
  const on = state === "listening" || state === "connecting";
  const label =
    state === "unavailable" ? "Voice isn’t available (the server needs DEEPGRAM_API_KEY)"
    : on ? "Stop talking to VoiceGraph"
    : "Talk to VoiceGraph";
  return (
    <button
      type="button"
      className={`mic ${on ? "on" : ""}`}
      aria-label={label}
      title={label}
      aria-pressed={on}
      disabled={state === "unavailable" || state === "connecting"}
      onClick={on ? onStop : onStart}
    >
      <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
        <path
          fill="currentColor"
          d="M12 14a3 3 0 0 0 3-3V5a3 3 0 1 0-6 0v6a3 3 0 0 0 3 3Zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.92V21h2v-3.08A7 7 0 0 0 19 11h-2Z"
        />
      </svg>
    </button>
  );
}

/** Shown while listening: what Flux hears right now. */
export function VoiceBar({ state, caption }: { state: VoiceState; caption: string }) {
  if (state !== "listening" && state !== "connecting") return null;
  return (
    <div className="voice-bar" role="status" aria-live="polite">
      <span className="pulse" aria-hidden="true" />
      <span className="caption">
        {state === "connecting" ? "Connecting…" : caption || "Listening — speak whenever you’re ready. Say “bye” to stop."}
      </span>
    </div>
  );
}

/** Barge-in is fixed for a session, so it's chosen before starting one. */
export function BargeInOption({
  state,
  bargeIn,
  onChange,
}: {
  state: VoiceState;
  bargeIn: boolean;
  onChange: (value: boolean) => void;
}) {
  if (state === "unavailable") return null;
  const live = state === "listening" || state === "connecting";
  return (
    <label className="small muted barge" title={live ? "Applies the next time you start talking" : undefined}>
      <input type="checkbox" checked={bargeIn} disabled={live} onChange={(e) => onChange(e.target.checked)} />
      Let me interrupt by talking (works best with headphones)
    </label>
  );
}
