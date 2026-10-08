import type { ThreadSummary } from "../api/types";

function ago(iso: string | null): string {
  if (!iso) return "";
  const seconds = (Date.now() - new Date(iso).getTime()) / 1000;
  if (seconds < 60) return "just now";
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} h ago`;
  return new Date(iso).toLocaleDateString();
}

type Props = {
  threads: ThreadSummary[];
  current: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
  onDocuments: () => void;
};

export function Sidebar({ threads, current, onSelect, onNew, onDelete, onDocuments }: Props) {
  return (
    <aside className="sidebar">
      <div className="brand">VoiceGraph</div>
      <button className="primary wide" onClick={onNew}>
        + New conversation
      </button>
      <nav className="threads" aria-label="Conversations">
        {threads.length === 0 && <p className="muted small">No conversations yet.</p>}
        {threads.map((thread) => (
          <div key={thread.thread_id} className={`thread ${thread.thread_id === current ? "active" : ""}`}>
            <button className="thread-title" onClick={() => onSelect(thread.thread_id)} title={thread.title}>
              <span className="ellipsis">{thread.title}</span>
              <span className="muted small">
                {thread.turns} {thread.turns === 1 ? "question" : "questions"} · {ago(thread.updated_at)}
              </span>
            </button>
            <button
              className="icon"
              aria-label={`Delete “${thread.title}”`}
              title="Delete conversation"
              onClick={() => {
                if (confirm(`Delete “${thread.title}”? This can’t be undone.`)) onDelete(thread.thread_id);
              }}
            >
              ×
            </button>
          </div>
        ))}
      </nav>
      <button className="wide" onClick={onDocuments}>
        Your documents
      </button>
    </aside>
  );
}
