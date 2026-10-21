import { useEffect, useRef, useState } from "react";
import type { ThreadSummary } from "../api/types";

function ago(iso: string | null): string {
  if (!iso) return "";
  const seconds = (Date.now() - new Date(iso).getTime()) / 1000;
  if (seconds < 60) return "just now";
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} h ago`;
  return new Date(iso).toLocaleDateString();
}

const MAX_TITLE = 80; // backend/app/api/titles.py

type Props = {
  threads: ThreadSummary[];
  current: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (ids: string[]) => Promise<unknown>;
  onRename: (id: string, title: string | null) => Promise<unknown>;
  onDocuments: () => void;
};

const plural = (n: number) => `${n} conversation${n === 1 ? "" : "s"}`;

export function Sidebar({ threads, current, onSelect, onNew, onDelete, onRename, onDocuments }: Props) {
  const [selecting, setSelecting] = useState(false);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [menuFor, setMenuFor] = useState<string | null>(null);
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const menuRef = useRef<HTMLDivElement>(null);
  const editingRef = useRef<string | null>(null); // Enter/Escape and the blur that follows finish ONE rename

  // Close the ⋯ menu on a click elsewhere or Escape.
  useEffect(() => {
    if (!menuFor) return;
    const close = (event: Event) => {
      if (event instanceof KeyboardEvent ? event.key === "Escape" : !menuRef.current?.contains(event.target as Node)) {
        setMenuFor(null);
      }
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", close);
    };
  }, [menuFor]);

  // Forget selections of conversations that no longer exist.
  useEffect(() => {
    setSelected((old) => new Set([...old].filter((id) => threads.some((t) => t.thread_id === id))));
  }, [threads]);

  const startRename = (thread: ThreadSummary) => {
    setMenuFor(null);
    editingRef.current = thread.thread_id;
    setEditing(thread.thread_id);
    setDraft(thread.title);
  };

  const finishRename = (thread: ThreadSummary, save: boolean) => {
    if (editingRef.current !== thread.thread_id) return;
    editingRef.current = null;
    setEditing(null);
    const name = draft.trim();
    if (!save || name === thread.title) return;
    onRename(thread.thread_id, name || null); // empty: back to the first question
  };

  const toggle = (id: string) =>
    setSelected((old) => {
      const next = new Set(old);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  const stopSelecting = () => {
    setSelecting(false);
    setSelected(new Set());
  };

  const deleteSelected = async () => {
    const ids = threads.map((t) => t.thread_id).filter((id) => selected.has(id));
    if (!ids.length || !confirm(`Delete ${plural(ids.length)}? This can’t be undone.`)) return;
    await onDelete(ids);
    stopSelecting();
  };

  const allSelected = threads.length > 0 && selected.size === threads.length;

  return (
    <aside className="sidebar">
      <div className="brand">VoiceGraph</div>
      <button className="primary wide" onClick={onNew}>
        + New conversation
      </button>

      <div className="threads-head">
        {selecting ? (
          <>
            <label className="small">
              <input
                type="checkbox"
                checked={allSelected}
                onChange={() => setSelected(allSelected ? new Set() : new Set(threads.map((t) => t.thread_id)))}
              />{" "}
              Select all
            </label>
            <button className="link small" onClick={stopSelecting}>
              Cancel
            </button>
          </>
        ) : (
          <>
            <span className="muted small">Conversations</span>
            {threads.length > 0 && (
              <button className="link small" onClick={() => setSelecting(true)}>
                Select
              </button>
            )}
          </>
        )}
      </div>

      <nav className="threads" aria-label="Conversations">
        {threads.length === 0 && <p className="muted small">No conversations yet.</p>}
        {threads.map((thread) => {
          const id = thread.thread_id;
          const meta = `${thread.turns} ${thread.turns === 1 ? "question" : "questions"} · ${ago(thread.updated_at)}`;
          return (
            <div key={id} className={`thread ${id === current ? "active" : ""} ${selected.has(id) ? "selected" : ""}`}>
              {selecting && (
                <input
                  type="checkbox"
                  className="pick"
                  aria-label={`Select “${thread.title}”`}
                  checked={selected.has(id)}
                  onChange={() => toggle(id)}
                />
              )}
              {editing === id ? (
                <input
                  className="rename"
                  aria-label="New name"
                  autoFocus
                  maxLength={MAX_TITLE}
                  value={draft}
                  placeholder="Empty: use the first question"
                  onChange={(e) => setDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") finishRename(thread, true);
                    if (e.key === "Escape") finishRename(thread, false);
                  }}
                  onBlur={() => finishRename(thread, true)}
                />
              ) : (
                <button
                  className="thread-title"
                  onClick={() => (selecting ? toggle(id) : onSelect(id))}
                  onDoubleClick={() => !selecting && startRename(thread)}
                  title={`${thread.title} — double-click to rename`}
                >
                  <span className="ellipsis">{thread.title}</span>
                  <span className="muted small">{meta}</span>
                </button>
              )}
              {!selecting && editing !== id && (
                <div className="menu-anchor" ref={menuFor === id ? menuRef : undefined}>
                  <button
                    className="icon"
                    aria-label={`More actions for “${thread.title}”`}
                    aria-haspopup="menu"
                    aria-expanded={menuFor === id}
                    onClick={() => setMenuFor(menuFor === id ? null : id)}
                  >
                    ⋯
                  </button>
                  {menuFor === id && (
                    <div className="menu" role="menu">
                      <button role="menuitem" onClick={() => startRename(thread)}>
                        Rename
                      </button>
                      <button
                        role="menuitem"
                        className="danger"
                        onClick={() => {
                          setMenuFor(null);
                          if (confirm(`Delete “${thread.title}”? This can’t be undone.`)) onDelete([id]);
                        }}
                      >
                        Delete
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </nav>

      {selecting ? (
        <button className="danger-button wide" disabled={selected.size === 0} onClick={deleteSelected}>
          Delete {selected.size ? `(${selected.size})` : ""}
        </button>
      ) : (
        <button className="wide" onClick={onDocuments}>
          Your documents
        </button>
      )}
    </aside>
  );
}
