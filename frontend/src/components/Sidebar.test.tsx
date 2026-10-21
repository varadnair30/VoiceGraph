import { act, cleanup, render, renderHook, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ThreadSummary } from "../api/types";
import { useConversation } from "../state/useConversation";
import { Sidebar } from "./Sidebar";

const THREADS: ThreadSummary[] = [
  { thread_id: "t1", title: "How many casual leave days?", turns: 2, updated_at: null },
  { thread_id: "t2", title: "Notice period for managers", turns: 1, updated_at: null },
  { thread_id: "t3", title: "What is my CTC?", turns: 1, updated_at: null },
];

function setup() {
  const props = {
    threads: THREADS,
    current: "t1",
    onSelect: vi.fn(),
    onNew: vi.fn(),
    onDelete: vi.fn(async () => {}),
    onRename: vi.fn(async () => {}),
    onDocuments: vi.fn(),
  };
  render(<Sidebar {...props} />);
  return props;
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("renaming a conversation", () => {
  it("double-click, type, Enter — saved once", async () => {
    const props = setup();
    await userEvent.dblClick(screen.getByText("Notice period for managers"));
    const box = screen.getByLabelText("New name");
    await userEvent.clear(box);
    await userEvent.type(box, "Managers' notice{Enter}");

    expect(props.onRename).toHaveBeenCalledTimes(1);
    expect(props.onRename).toHaveBeenCalledWith("t2", "Managers' notice");
    expect(screen.queryByLabelText("New name")).toBeNull();
  });

  it("from the ⋯ menu; Escape cancels; an empty name goes back to the first question", async () => {
    const props = setup();
    await userEvent.click(screen.getByLabelText("More actions for “What is my CTC?”"));
    await userEvent.click(screen.getByRole("menuitem", { name: "Rename" }));
    await userEvent.type(screen.getByLabelText("New name"), " (draft){Escape}");
    expect(props.onRename).not.toHaveBeenCalled();

    await userEvent.dblClick(screen.getByText("What is my CTC?"));
    await userEvent.clear(screen.getByLabelText("New name"));
    await userEvent.keyboard("{Enter}");
    expect(props.onRename).toHaveBeenCalledWith("t3", null);
  });
});

describe("deleting several conversations", () => {
  it("select some, delete them in one go", async () => {
    vi.stubGlobal("confirm", vi.fn(() => true));
    const props = setup();
    await userEvent.click(screen.getByRole("button", { name: "Select" }));
    await userEvent.click(screen.getByLabelText("Select “What is my CTC?”"));
    await userEvent.click(screen.getByText("How many casual leave days?")); // a click on the title ticks it too
    await userEvent.click(screen.getByRole("button", { name: "Delete (2)" }));

    expect(confirm).toHaveBeenCalledWith("Delete 2 conversations? This can’t be undone.");
    expect(props.onDelete).toHaveBeenCalledWith(["t1", "t3"]); // in list order
    expect(props.onSelect).not.toHaveBeenCalled(); // selecting never opens one
    expect(screen.queryByRole("button", { name: /Delete \(/ })).toBeNull(); // back to normal mode
  });

  it("select all, or change your mind", async () => {
    vi.stubGlobal("confirm", vi.fn(() => false));
    const props = setup();
    await userEvent.click(screen.getByRole("button", { name: "Select" }));
    await userEvent.click(screen.getByLabelText("Select all"));
    await userEvent.click(screen.getByRole("button", { name: "Delete (3)" }));
    expect(props.onDelete).not.toHaveBeenCalled(); // confirm said no

    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.getByRole("button", { name: "Your documents" })).toBeTruthy();
  });
});

describe("the conversation hook", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        const body =
          url === "/api/threads/delete"
            ? { deleted: ["t1"], skipped: [{ thread_id: "t2", code: "thread_busy", message: "busy" }] }
            : url === "/api/threads/t3" && init?.method === "PATCH"
              ? { thread_id: "t3", title: "Pay", renamed: true }
              : { threads: [] };
        return new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
      }),
    );
  });

  it("says which conversations were in use and weren't deleted", async () => {
    const { result } = renderHook(() => useConversation());
    act(() => result.current.adoptThread("t1"));
    await act(() => result.current.remove(["t1", "t2"]));

    expect(result.current.threadId).toBeNull(); // the open one was deleted: a fresh conversation
    expect(result.current.notice).toBe("1 conversation is still in use (an answer or a voice session) and wasn't deleted.");
  });

  it("sends a rename and keeps the list's order", async () => {
    const { result } = renderHook(() => useConversation());
    await act(() => result.current.rename("t3", "  Pay  "));
    expect(fetch).toHaveBeenCalledWith("/api/threads/t3", expect.objectContaining({ method: "PATCH", body: '{"title":"Pay"}' }));
  });
});
