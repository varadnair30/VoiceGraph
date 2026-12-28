"""Stage 5 tests — FastAPI + SSE, fully offline.

The real app (create_app) runs against a graph built from fakes and a real
AsyncSqliteSaver on a temp file, driven through httpx's ASGI transport. The
app's lifespan is entered explicitly (ASGITransport doesn't run it), which
also lets the restart test start a genuinely new app + saver on the same file.
"""

import asyncio
import json
import threading
from contextlib import asynccontextmanager

import httpx
import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from app.api.progress import ProgressHub
from app.api.server import AppRuntime, create_app
from app.graph.build import build_graph
from app.graph.nodes.contextualize_question import Contextualized
from app.graph.nodes.reflect import Reflection

pytestmark = pytest.mark.anyio

LOCAL_DOCS = [Document(page_content="A conditional edge routes on state.", metadata={"source": "basics.md"})]
WEB_DOCS = [Document(page_content="Canberra is the capital.", metadata={"source": "web: https://example.org"})]
CRITIQUE = "Claim X is not in any chunk."


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeRetriever:
    def invoke(self, query: str):
        return list(LOCAL_DOCS)


class ScriptedCritic:
    """Pops verdicts (True = grounded); grounded forever once the script runs out."""

    def __init__(self, *verdicts: bool):
        self.verdicts = list(verdicts)

    def __call__(self, question, documents, answer):
        grounded = self.verdicts.pop(0) if self.verdicts else True
        return Reflection(critique="" if grounded else CRITIQUE, grounded=grounded)


def clear(question, history):
    return Contextualized(next_step="search", question=question)


def factory(
    *,
    grader=lambda question, query, doc: True,
    critic=None,
    contextualizer=clear,
    max_generation_retries=None,
    web=True,
):
    def build(checkpointer):
        graph = build_graph(
            model=GenericFakeChatModel(
                messages=iter([AIMessage(content=f"answer {i}") for i in range(1, 20)])
            ),
            grader_model=GenericFakeChatModel(
                messages=iter([AIMessage(content=f"rewrite {i}") for i in range(1, 20)])
            ),
            retriever=FakeRetriever(),
            grader=grader,
            contextualizer=contextualizer,
            critic=critic or ScriptedCritic(),
            max_retrieval_retries=1,
            max_generation_retries=max_generation_retries,
            checkpointer=checkpointer,
            searcher=(lambda query: list(WEB_DOCS)) if web else None,
        )
        return AppRuntime(graph)

    return build


@asynccontextmanager
async def running_app(build, db):
    app = create_app(build, db)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield app, client


def parse_sse(text: str) -> list[dict]:
    events = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        data = [line[5:].strip() for line in block.split("\n") if line.startswith("data:")]
        if data:
            events.append(json.loads("\n".join(data)))
    return events


async def stream(client, url: str, body: dict) -> list[dict]:
    response = await client.post(url, json=body)
    assert response.status_code == 200, response.text
    return parse_sse(response.text)


def types(events):
    return [e["type"] for e in events]


def tokens(events):
    return "".join(e["text"] for e in events if e["type"] == "token")


def never_relevant(question, query, doc):
    return False


async def test_chat_streams_thread_nodes_tokens_final_in_order(tmp_path):
    async with running_app(factory(), tmp_path / "db") as (_, client):
        events = await stream(client, "/chat", {"question": "what is a conditional edge?"})

    assert events[0]["type"] == "thread"
    nodes = [e["node"] for e in events if e["type"] == "node"]
    assert nodes == ["contextualize_question", "retrieve", "grade_documents", "generate", "reflect"]
    assert tokens(events) == "answer 1"
    first_token = types(events).index("token")
    assert types(events).index("node") < first_token < len(events) - 1
    final = events[-1]
    assert final["type"] == "final"
    assert final["answer"] == "answer 1"
    assert final["grounded"] is True
    assert final["sources"] == ["basics.md"]


async def test_only_generate_tokens_reach_the_client(tmp_path):
    """transform_query's LLM streams "rewrite 1" — it must never be sent."""
    retry_then_relevant = lambda question, query, doc: query == "rewrite 1"  # noqa: E731
    async with running_app(factory(grader=retry_then_relevant), tmp_path / "db") as (_, client):
        events = await stream(client, "/chat", {"question": "what is a conditional edge?"})

    assert any(e.get("node") == "transform_query" for e in events)
    assert tokens(events) == "answer 1"
    assert "rewrite" not in tokens(events)


async def test_first_event_is_the_thread_id_and_it_is_resumable(tmp_path):
    async with running_app(factory(), tmp_path / "db") as (_, client):
        created = await stream(client, "/chat", {"question": "q one"})
        thread_id = created[0]["thread_id"]
        again = await stream(client, "/chat", {"question": "q two", "thread_id": thread_id})
        thread = (await client.get(f"/threads/{thread_id}")).json()

    assert created[0] == {"type": "thread", "thread_id": thread_id}
    assert again[0] == {"type": "thread", "thread_id": thread_id}
    assert [m["content"] for m in thread["messages"]] == ["q one", "answer 1", "q two", "answer 2"]
    assert thread["last"]["answer"] == "answer 2"


async def test_gate_interrupt_then_resume_with_web_results(tmp_path):
    async with running_app(factory(grader=never_relevant), tmp_path / "db") as (_, client):
        paused = await stream(client, "/chat", {"question": "capital of australia?"})
        thread_id = paused[0]["thread_id"]
        thread = (await client.get(f"/threads/{thread_id}")).json()
        resumed = await stream(client, f"/threads/{thread_id}/resume", {"approved": True})

    assert paused[-1]["type"] == "interrupt" and "final" not in types(paused)
    assert "search the web" in paused[-1]["proposal"]["proposal"]
    assert thread["pending"]["question"] == "capital of australia?"
    assert thread["last"] is None
    assert resumed[0] == {"type": "thread", "thread_id": thread_id}
    nodes = [e["node"] for e in resumed if e["type"] == "node"]
    assert nodes == ["propose_web_search", "web_search", "generate", "reflect"]
    final = resumed[-1]
    assert final["from_web"] is True and final["sources"] == ["web: https://example.org"]


async def test_resume_errors_have_distinct_status_and_codes(tmp_path):
    async with running_app(factory(), tmp_path / "db") as (_, client):
        unknown = await client.post("/threads/nope/resume", json={"approved": True})
        events = await stream(client, "/chat", {"question": "q"})
        not_paused = await client.post(
            f"/threads/{events[0]['thread_id']}/resume", json={"approved": True}
        )
        not_a_bool = await client.post(
            f"/threads/{events[0]['thread_id']}/resume", json={"approved": "yes"}
        )

    assert unknown.status_code == 404 and unknown.json()["detail"]["code"] == "thread_not_found"
    assert not_paused.status_code == 409
    assert not_paused.json()["detail"]["code"] == "nothing_to_resume"
    assert not_a_bool.status_code == 422  # StrictBool: the gate fails closed


async def test_new_question_while_paused_at_the_gate_is_rejected(tmp_path):
    async with running_app(factory(grader=never_relevant), tmp_path / "db") as (_, client):
        paused = await stream(client, "/chat", {"question": "capital?"})
        thread_id = paused[0]["thread_id"]
        response = await client.post("/chat", json={"question": "other", "thread_id": thread_id})

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "pending_web_search"


async def test_concurrent_run_on_the_same_thread_is_409(tmp_path):
    release = threading.Event()

    def slow_contextualizer(question, history):
        release.wait(timeout=5)  # holds the first run inside a graph node
        return clear(question, history)

    async with running_app(factory(contextualizer=slow_contextualizer), tmp_path / "db") as (app, client):
        registry = app.state.registry
        registry.start("t1", {"messages": [HumanMessage(content="first")]}, "first")
        busy = await client.post("/chat", json={"question": "second", "thread_id": "t1"})
        other_thread = registry.is_running("t2")
        release.set()
        await registry.wait("t1")
        after = await client.post("/chat", json={"question": "third", "thread_id": "t1"})

    assert busy.status_code == 409 and busy.json()["detail"]["code"] == "thread_busy"
    assert other_thread is False
    assert after.status_code == 200


async def test_rejected_answer_is_retracted_then_corrected(tmp_path):
    async with running_app(factory(critic=ScriptedCritic(False, True)), tmp_path / "db") as (_, client):
        events = await stream(client, "/chat", {"question": "q"})

    kinds = types(events)
    retract = kinds.index("answer_retracted")
    assert events[retract]["critique"] == CRITIQUE
    assert "unverified" not in kinds
    # The retraction precedes every token of the correction.
    assert "".join(e["text"] for e in events[:retract] if e["type"] == "token") == "answer 1"
    assert "".join(e["text"] for e in events[retract:] if e["type"] == "token") == "answer 2"
    assert events[-1]["grounded"] is True and events[-1]["answer"] == "answer 2"


@pytest.mark.parametrize(("cap", "retractions"), [(0, 0), (1, 1)])
async def test_rejected_at_the_cap_is_unverified_not_retracted(tmp_path, cap, retractions):
    critic = ScriptedCritic(*([False] * (cap + 1)))
    build = factory(critic=critic, max_generation_retries=cap)
    async with running_app(build, tmp_path / "db") as (_, client):
        events = await stream(client, "/chat", {"question": "q"})

    kinds = types(events)
    assert kinds.count("answer_retracted") == retractions
    assert kinds.count("unverified") == 1 and kinds.index("unverified") == len(kinds) - 2
    final = events[-1]
    assert final["grounded"] is False and final["critique"] == CRITIQUE


async def test_clarify_turn_has_no_tokens_and_no_verdict(tmp_path):
    unclear = lambda question, history: Contextualized(  # noqa: E731
        next_step="ask_back", clarifying_question="What does 'it' refer to?"
    )
    async with running_app(factory(contextualizer=unclear), tmp_path / "db") as (_, client):
        events = await stream(client, "/chat", {"question": "what is it?"})

    assert "token" not in types(events)
    final = events[-1]
    assert final["clarification"] is True
    assert final["answer"] == "What does 'it' refer to?"
    assert final["grounded"] is None  # nothing was checked


async def test_final_carries_per_node_timings(tmp_path):
    retry_then_relevant = lambda question, query, doc: query == "rewrite 1"  # noqa: E731
    async with running_app(factory(grader=retry_then_relevant), tmp_path / "db") as (_, client):
        events = await stream(client, "/chat", {"question": "q"})

    final = events[-1]
    assert final["timings"]["retrieve"]["runs"] == 2
    assert set(final["timings"]) == {
        "contextualize_question", "retrieve", "grade_documents",
        "transform_query", "generate", "reflect",
    }
    assert all(t["seconds"] >= 0 for t in final["timings"].values())
    assert final["time_to_first_token"] is not None and final["time_to_first_token"] >= 0


async def test_pause_survives_an_api_restart(tmp_path):
    db = tmp_path / "db"
    async with running_app(factory(grader=never_relevant), db) as (_, client):
        paused = await stream(client, "/chat", {"question": "capital?"})
    thread_id = paused[0]["thread_id"]
    # App A, its saver and its connection are gone. App B starts from scratch.
    async with running_app(factory(grader=never_relevant), db) as (_, client):
        thread = (await client.get(f"/threads/{thread_id}")).json()
        resumed = await stream(client, f"/threads/{thread_id}/resume", {"approved": True})

    assert thread["pending"]["question"] == "capital?"
    assert resumed[-1]["type"] == "final" and resumed[-1]["from_web"] is True


async def test_a_run_is_not_cancelled_when_its_client_goes_away(tmp_path):
    """The response only READS the run's queue: abandoning it (what a closed
    tab does to the response) leaves the run to finish and persist."""
    async with running_app(factory(), tmp_path / "db") as (app, client):
        registry = app.state.registry
        queue = registry.start("t1", {"messages": [HumanMessage(content="q")]}, "q")
        await asyncio.wait_for(queue.get(), timeout=5)  # one event, then "disconnect"
        await asyncio.wait_for(registry.wait("t1"), timeout=5)
        thread = (await client.get("/threads/t1")).json()

    assert thread["running"] is False
    assert thread["last"]["answer"] == "answer 1"


async def test_health(tmp_path):
    async with running_app(factory(), tmp_path / "db") as (_, client):
        response = await client.get("/health")
    assert response.json() == {"status": "ok", "voice": False}  # no voice config in the fakes


async def test_threads_are_listed_newest_first_with_their_first_question(tmp_path):
    async with running_app(factory(), tmp_path / "db") as (_, client):
        first = (await stream(client, "/chat", {"question": "what is a conditional edge?"}))[0]["thread_id"]
        second = (await stream(client, "/chat", {"question": "x" * 120}))[0]["thread_id"]
        await stream(client, "/chat", {"question": "and a follow-up", "thread_id": first})
        listed = (await client.get("/threads")).json()["threads"]

    assert [t["thread_id"] for t in listed] == [first, second]  # the follow-up made `first` the newest
    assert listed[0]["title"] == "what is a conditional edge?" and listed[0]["turns"] == 2
    assert len(listed[1]["title"]) == 80 and listed[1]["title"].endswith("…")
    assert all(t["updated_at"] for t in listed)


async def test_a_thread_can_be_deleted(tmp_path):
    async with running_app(factory(), tmp_path / "db") as (_, client):
        thread_id = (await stream(client, "/chat", {"question": "q"}))[0]["thread_id"]
        deleted = await client.delete(f"/threads/{thread_id}")
        gone = await client.get(f"/threads/{thread_id}")
        again = await client.delete(f"/threads/{thread_id}")
        listed = (await client.get("/threads")).json()["threads"]

    assert deleted.json() == {"deleted": thread_id}
    assert gone.status_code == 404 and again.status_code == 404
    assert listed == []


async def test_progress_hub_replays_the_current_state_then_streams_live():
    hub = ProgressHub()
    hub.bind(asyncio.get_running_loop())
    hub.publish({"file": "a.pdf", "stage": "parsing", "done": 0, "total": 4})
    hub.publish({"file": "a.pdf", "stage": "parsing", "done": 2, "total": 4})
    await asyncio.sleep(0)  # deliveries are scheduled on the loop

    received = []

    async def listen():
        async for event in hub.subscribe():
            received.append(event)
            if event["stage"] == "done":
                return

    listener = asyncio.create_task(listen())
    await asyncio.sleep(0)
    threading.Thread(target=hub.publish, args=({"stage": "done", "added": 3, "removed": 0},)).start()
    await asyncio.wait_for(listener, 2)

    assert [(e.get("file"), e["stage"], e.get("done")) for e in received] == [
        ("a.pdf", "parsing", 2),  # only the LATEST state per file is replayed
        (None, "done", None),
    ]
    late = []

    async def late_listener():
        async for event in hub.subscribe():
            late.append(event)

    task = asyncio.create_task(late_listener())
    await asyncio.sleep(0.05)
    task.cancel()
    assert late == []  # a finished sync leaves nothing to replay


async def test_a_conversation_can_be_renamed_without_moving_it(tmp_path):
    async with running_app(factory(), tmp_path / "db") as (_, client):
        older = (await stream(client, "/chat", {"question": "first question"}))[0]["thread_id"]
        newer = (await stream(client, "/chat", {"question": "second question"}))[0]["thread_id"]
        renamed = await client.patch(f"/threads/{older}", json={"title": "  Leave   policy  "})
        listed = (await client.get("/threads")).json()["threads"]
        cleared = await client.patch(f"/threads/{older}", json={"title": ""})
        after_clear = (await client.get("/threads")).json()["threads"]
        too_long = await client.patch(f"/threads/{older}", json={"title": "x" * 81})
        missing = await client.patch("/threads/nope", json={"title": "x"})

    assert renamed.json() == {"thread_id": older, "title": "Leave policy", "renamed": True}
    assert [(t["thread_id"], t["title"], t["renamed"]) for t in listed] == [
        (newer, "second question", False),
        (older, "Leave policy", True),  # renaming is not activity: still second
    ]
    assert cleared.json() == {"thread_id": older, "title": "first question", "renamed": False}
    assert after_clear[1]["title"] == "first question"
    assert too_long.status_code == 422 and too_long.json()["detail"]["code"] == "title_too_long"
    assert missing.status_code == 404


async def test_names_are_kept_with_the_conversations(tmp_path):
    """Same database as the checkpoints: a restarted server still has them."""
    async with running_app(factory(), tmp_path / "db") as (_, client):
        thread_id = (await stream(client, "/chat", {"question": "q"}))[0]["thread_id"]
        await client.patch(f"/threads/{thread_id}", json={"title": "Kept"})
    async with running_app(factory(), tmp_path / "db") as (_, client):
        listed = (await client.get("/threads")).json()["threads"]

    assert listed[0]["title"] == "Kept"


async def test_several_conversations_are_deleted_at_once_and_busy_ones_are_skipped(tmp_path):
    async with running_app(factory(), tmp_path / "db") as (app, client):
        ids = [(await stream(client, "/chat", {"question": f"q{i}"}))[0]["thread_id"] for i in range(3)]
        await client.patch(f"/threads/{ids[0]}", json={"title": "Named"})
        app.state.registry.hold(ids[2])  # e.g. a voice session is using it
        result = (await client.post("/threads/delete", json={"thread_ids": [ids[0], ids[1], "nope", ids[2], ids[0]]})).json()
        app.state.registry.release(ids[2])
        listed = [t["thread_id"] for t in (await client.get("/threads")).json()["threads"]]
        names = await app.state.titles.get(ids)
        empty = await client.post("/threads/delete", json={"thread_ids": []})

    assert result["deleted"] == [ids[0], ids[1]]
    assert [(s["thread_id"], s["code"]) for s in result["skipped"]] == [("nope", "thread_not_found"), (ids[2], "thread_busy")]
    assert listed == [ids[2]] and names == {}  # the deleted one's name went with it
    assert empty.status_code == 422
