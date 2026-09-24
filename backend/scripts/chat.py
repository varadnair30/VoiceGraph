"""Stage 0 — "Hello, Graph": terminal chat over the single-node graph.

Run from the repo root:

    uv run python backend/scripts/chat.py

What to observe (the Stage 0 learning objectives):
  1. You type a question -> invoke() puts it into state["messages"].
  2. The `answer` node receives the FULL state, returns a PARTIAL state
     ({"messages": [ai_message]}), and the add_messages reducer appends it.
  3. invoke() returns the FINAL state — the answer is the last message.
  4. With LANGSMITH_TRACING=true in .env, a trace appears in LangSmith
     showing START -> answer -> END.

Then do the bridge exercise: open PatchPilot's graph/build.py — it should
suddenly read as obvious (same StateGraph/add_node/compile skeleton).
"""

from dotenv import load_dotenv

load_dotenv()  # must run before graph imports so LangSmith env vars apply

from langchain_core.messages import HumanMessage

from app.graph.build import build_graph


def main() -> None:
    graph = build_graph()
    print("VoiceGraph — Stage 0 (type 'exit' to quit)")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
        result = graph.invoke({"messages": [HumanMessage(content=question)]})
        print(f"\nGraph: {result['messages'][-1].content}")


if __name__ == "__main__":
    main()
