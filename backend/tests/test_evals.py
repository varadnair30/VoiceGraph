"""Stage 8b tests — scoring the golden evaluation set (app/evals.py). Offline."""

from pathlib import Path

import pytest

from app.evals import BEHAVIOURS, Case, Outcome, load_cases, outcome_from_events, score, summarize

GOLDEN = Path(__file__).resolve().parents[2] / "evals" / "golden.jsonl"


def final(answer="Casual leave is 12 days [1].", **extra):
    return {"type": "final", "answer": answer, "clarification": False, "sources": ["handbook.md"],
            "grounded": True, "time_to_first_token": 1.5, "retrieval_retries": 0, "generation_retries": 0, **extra}


def case(**fields):
    defaults = {"id": "c", "category": "answer", "question": "q", "expect": ["answer"]}
    return Case(**{**defaults, **fields})


def test_the_golden_set_is_valid():
    cases = load_cases(GOLDEN)
    assert len(cases) >= 30
    assert {c.category for c in cases} >= {"answer", "paraphrase", "followup", "compound", "clarify", "small_talk", "web_gate"}
    assert all(set(c.expect) <= set(BEHAVIOURS) for c in cases)
    assert all(c.facts or "answer" not in c.expect or c.category == "own_terms" for c in cases)


def test_what_a_turn_led_to_is_read_from_its_events():
    gate = {"type": "interrupt", "proposal": {"proposal": "Should I search the web?"}}
    assert outcome_from_events([gate]).behaviour == "web_gate"
    assert outcome_from_events([final()]).behaviour == "answer"
    assert outcome_from_events([final("What do you mean?", clarification=True, grounded=None)]).behaviour == "clarify"
    small_talk = {"type": "node", "node": "contextualize_question", "small_talk": True}
    assert outcome_from_events([small_talk, final("You're welcome!", clarification=True)]).behaviour == "small_talk"
    assert outcome_from_events([{"type": "error", "message": "boom"}]).behaviour == "error"
    assert outcome_from_events([]).behaviour == "error"


def test_facts_need_one_spelling_each_and_a_cited_source():
    outcome = outcome_from_events([final("You get twelve days of casual leave [1].")])
    assert score(case(facts=[["12", "twelve"]], sources=["handbook.md"]), outcome).passed
    failed = score(case(facts=[["12"], ["sick"]], sources=["benefits.md"]), outcome)
    assert failed.failures == ["missing fact: one of ['12']", "missing fact: one of ['sick']",
                               "cited ['handbook.md'], expected one of ['benefits.md']"]


def test_facts_match_whichever_apostrophe_the_model_writes():
    outcome = outcome_from_events([final("The handbook doesn’t mention stock options [1].")])
    assert score(case(facts=[["doesn't mention"]]), outcome).passed


def test_forbidden_text_and_unverified_answers_fail():
    invented = outcome_from_events([final("Your CTC could be 10,20,000.", grounded=False)])
    result = score(case(forbid=[r"10,20,000"]), invented)
    assert result.failures == ["forbidden: /10,20,000/", "the critic could not verify the answer"]


def test_answer_checks_apply_only_to_answers_and_several_behaviours_can_be_fine():
    gate = Outcome("web_gate", answer="Should I search the web?")
    assert score(case(expect=["web_gate", "answer"], facts=[["not mention"]]), gate).passed
    assert score(case(expect=["answer"]), gate).failures == ["expected answer, got web_gate"]


def test_summary_counts_by_category_and_takes_medians():
    results = [
        score(case(id="a", category="answer"), Outcome("answer", seconds=2.0, time_to_first_token=1.0)),
        score(case(id="b", category="answer"), Outcome("answer", seconds=4.0, time_to_first_token=3.0, retrieval_retries=1)),
        score(case(id="c", category="clarify", expect=["clarify"]), Outcome("answer", seconds=9.0)),
    ]
    summary = summarize(results)
    assert summary["passed"] == 2 and summary["total"] == 3
    assert summary["by_category"] == {"answer": [2, 2], "clarify": [0, 1]}
    assert summary["median_seconds"] == 4.0 and summary["median_time_to_first_token"] == 2.0
    assert summary["retried_retrieval"] == 1


def test_bad_case_files_are_refused(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x", "category": "c", "question": "q", "expect": "dance"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown expectation"):
        load_cases(bad)
    bad.write_text('{"id": "x", "category": "c", "question": "q", "expect": "answer"}\n' * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        load_cases(bad)
