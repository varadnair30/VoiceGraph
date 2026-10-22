import { useEffect, useRef, useState } from "react";
import { Answer } from "./components/Answer";
import { Composer } from "./components/Composer";
import { DocumentsPanel } from "./components/DocumentsPanel";
import { GateCard } from "./components/GateCard";
import { Sidebar } from "./components/Sidebar";
import { BargeInOption, MicButton, VoiceBar } from "./components/VoiceControls";
import { useConversation } from "./state/useConversation";
import { useVoice } from "./voice/useVoice";

export default function App() {
  const chat = useConversation();
  const [showDocuments, setShowDocuments] = useState(false);
  const [showSidebar, setShowSidebar] = useState(false); // phones: the sidebar is a drawer
  const bottom = useRef<HTMLDivElement>(null);
  const voice = useVoice({
    threadId: chat.threadId,
    onThread: chat.adoptThread,
    onEvent: chat.voiceEvent,
    onEnd: (reason) => {
      if (reason) {
        chat.setNotice(reason);
        if (chat.threadId) chat.select(chat.threadId); // resync with what the server kept
      }
      chat.refreshThreads();
    },
  });
  const talking = voice.state === "listening" || voice.state === "connecting";

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end" });
  }, [chat.messages.length, chat.turn?.text, chat.turn?.status, chat.turn?.phase]);

  const turn = chat.turn;
  const paused = turn?.phase === "paused" && turn.proposal;

  return (
    <div className={`app ${showDocuments ? "with-documents" : ""} ${showSidebar ? "sidebar-open" : ""}`}>
      <Sidebar
        threads={chat.threads}
        current={chat.threadId}
        onSelect={(id) => {
          setShowSidebar(false);
          chat.select(id);
        }}
        onNew={() => {
          setShowSidebar(false);
          chat.startNew();
        }}
        onDelete={chat.remove}
        onRename={chat.rename}
        onDocuments={() => setShowDocuments((open) => !open)}
      />

      <main className="chat">
        <header className="chat-header">
          <button className="icon menu" aria-label="Conversations" onClick={() => setShowSidebar((open) => !open)}>
            ☰
          </button>
          <span className="muted small">
            {chat.threadId ? `Conversation ${chat.threadId.slice(0, 8)}` : "New conversation"}
          </span>
        </header>

        <div className="messages">
          {chat.notice && <p className="note">{chat.notice}</p>}
          {chat.messages.length === 0 && !turn && (
            <div className="empty">
              <h1>Ask about your documents</h1>
              <p className="muted">
                Answers come from the files you add, with sources. If they don’t cover a question, I’ll ask before
                searching the web.
              </p>
            </div>
          )}
          {chat.messages.map((message, i) =>
            message.role === "user" ? (
              <div key={i} className="message user">
                <div className="text">{message.content}</div>
              </div>
            ) : (
              <Answer
                key={i}
                text={message.content}
                final={message.final}
                steps={message.steps}
                retractions={message.retractions}
                unverified={message.unverified}
                error={message.error}
              />
            ),
          )}
          {turn?.phase === "running" && (
            <Answer text={turn.text} status={turn.status} steps={turn.steps} retractions={turn.retractions} />
          )}
          {paused && (
            <GateCard
              proposal={turn.proposal!}
              onAnswer={chat.answer}
              disabled={chat.busy}
              voice={talking}
              textShown={turn.proposalShown}
            />
          )}
          <div ref={bottom} />
        </div>

        <VoiceBar state={voice.state} caption={voice.caption} />
        <Composer
          onSend={chat.send}
          disabled={chat.busy || talking}
          placeholder={
            talking ? "Listening… (stop the mic to type)"
            : paused ? "Answer the question above first — or ask something new"
            : "Ask a question…"
          }
          extra={<MicButton state={voice.state} onStart={voice.start} onStop={voice.stop} />}
        />
        <div className="composer-options">
          <BargeInOption state={voice.state} bargeIn={voice.bargeIn} onChange={voice.toggleBargeIn} />
        </div>
      </main>

      {showDocuments && <DocumentsPanel onClose={() => setShowDocuments(false)} />}
    </div>
  );
}
