import { useState, type ReactNode } from "react";

/** The question box. Enter sends, Shift+Enter adds a line. */
export function Composer({
  onSend,
  disabled,
  placeholder,
  extra,
}: {
  onSend: (text: string) => void;
  disabled: boolean;
  placeholder: string;
  extra?: ReactNode; // e.g. the mic button
}) {
  const [text, setText] = useState("");
  const send = () => {
    const question = text.trim();
    if (!question || disabled) return;
    onSend(question);
    setText("");
  };
  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        send();
      }}
    >
      {extra}
      <textarea
        aria-label="Your question"
        rows={1}
        value={text}
        placeholder={placeholder}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            send();
          }
        }}
      />
      <button className="primary" type="submit" disabled={disabled || !text.trim()}>
        Send
      </button>
    </form>
  );
}
