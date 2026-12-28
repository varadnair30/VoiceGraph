"""Stage 8: the golden evaluation set — scoring, kept separate from running.

A case (evals/golden.jsonl) says what a question should LEAD TO, not the exact
words of the answer:

    {"id", "category", "question",
     "history": [...],          earlier questions in the same thread (answers not scored)
     "expect": "answer" | "clarify" | "small_talk" | "web_gate"  (or a list of acceptable ones),
     "facts": [["12", "twelve"], ...],   each inner list: at least one must appear (answers only)
     "sources": ["acme_handbook.md"],    at least one must be cited (answers only)
     "forbid": ["regex", ...]}           must NOT appear — e.g. an invented total (answers only)

What a turn led to is read from the same telemetry events the API streams
(app/api/events.py): an `interrupt` is the web-search gate; a `final` with
`clarification` is a clarifying question — or small talk, when
contextualize_question said so; any other `final` is an answer.

Deterministic checks only: an LLM judge would add cost and its own noise.
Facts are short, distinctive strings chosen to survive rephrasing.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

BEHAVIOURS = ("answer", "clarify", "small_talk", "web_gate")


@dataclass
class Case:
    id: str
    category: str
    question: str
    expect: list[str]
    history: list[str] = field(default_factory=list)
    facts: list[list[str]] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    forbid: list[str] = field(default_factory=list)


@dataclass
class Outcome:
    behaviour: str
    answer: str = ""
    sources: list[str] = field(default_factory=list)
    grounded: bool | None = None
    seconds: float = 0.0
    time_to_first_token: float | None = None
    retrieval_retries: int = 0
    generation_retries: int = 0


@dataclass
class Result:
    case: Case
    outcome: Outcome
    failures: list[str]

    @property
    def passed(self) -> bool:
        return not self.failures


def load_cases(path: str | Path) -> list[Case]:
    cases = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        data = json.loads(line)
        expect = data["expect"] if isinstance(data["expect"], list) else [data["expect"]]
        unknown = set(expect) - set(BEHAVIOURS)
        if unknown:
            raise ValueError(f"line {number}: unknown expectation {sorted(unknown)}")
        cases.append(Case(
            id=data["id"], category=data["category"], question=data["question"], expect=expect,
            history=data.get("history", []), facts=data.get("facts", []),
            sources=data.get("sources", []), forbid=data.get("forbid", []),
        ))
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("case ids must be unique")
    return cases


def outcome_from_events(events: list[dict], seconds: float = 0.0) -> Outcome:
    """What a turn led to, from its telemetry events."""
    small_talk = any(e.get("node") == "contextualize_question" and e.get("small_talk") for e in events)
    for event in reversed(events):
        if event["type"] == "interrupt":
            return Outcome("web_gate", answer=event["proposal"]["proposal"], seconds=seconds)
        if event["type"] == "final":
            behaviour = ("small_talk" if small_talk else "clarify") if event["clarification"] else "answer"
            return Outcome(
                behaviour,
                answer=event["answer"],
                sources=list(event["sources"]),
                grounded=event["grounded"],
                seconds=seconds,
                time_to_first_token=event.get("time_to_first_token"),
                retrieval_retries=event.get("retrieval_retries", 0),
                generation_retries=event.get("generation_retries", 0),
            )
        if event["type"] == "error":
            return Outcome("error", answer=event.get("message", ""), seconds=seconds)
    return Outcome("error", answer="the turn produced no final event", seconds=seconds)


def score(case: Case, outcome: Outcome) -> Result:
    failures = []
    if outcome.behaviour not in case.expect:
        failures.append(f"expected {' or '.join(case.expect)}, got {outcome.behaviour}")
    if outcome.behaviour == "answer":
        text = outcome.answer.lower().replace("’", "'")  # facts are written with a plain apostrophe
        for options in case.facts:
            if not any(option.lower() in text for option in options):
                failures.append(f"missing fact: one of {options}")
        if case.sources and not set(case.sources) & set(outcome.sources):
            failures.append(f"cited {outcome.sources or 'nothing'}, expected one of {case.sources}")
        for pattern in case.forbid:
            if re.search(pattern, outcome.answer, re.IGNORECASE):
                failures.append(f"forbidden: /{pattern}/")
        if outcome.grounded is False:
            failures.append("the critic could not verify the answer")
    return Result(case, outcome, failures)


def summarize(results: list[Result]) -> dict:
    by_category: dict[str, list[Result]] = {}
    for result in results:
        by_category.setdefault(result.case.category, []).append(result)
    answered = [r.outcome for r in results if r.outcome.behaviour == "answer"]
    ttfts = [o.time_to_first_token for o in answered if o.time_to_first_token is not None]
    return {
        "passed": sum(r.passed for r in results),
        "total": len(results),
        "by_category": {name: [sum(r.passed for r in rs), len(rs)] for name, rs in sorted(by_category.items())},
        "median_seconds": _median([r.outcome.seconds for r in results]),
        "median_time_to_first_token": _median(ttfts),
        "retried_retrieval": sum(o.retrieval_retries > 0 for o in answered),
        "regenerated": sum(o.generation_retries > 0 for o in answered),
    }


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    value = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return round(value, 2)
