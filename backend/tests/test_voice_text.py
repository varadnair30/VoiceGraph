"""Stage 6 tests — what gets spoken, in what pieces, and how yes/no is heard."""

import pytest

from app.voice.text import (
    SentenceBuffer,
    clean_spoken,
    gate_reply_question,
    is_goodbye,
    parse_yes_no,
    speakable,
    split_sentences,
)


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Canberra is the capital [1][2].", "Canberra is the capital."),
        ("Refunds are prorated [1, 3].", "Refunds are prorated."),
        ("It's Canberra, as the chunks [1], [2], and [3] say.", "It's Canberra, as the chunks say."),
        ("Both apply [1] and [2].", "Both apply."),
        ("According to a web search, it's Canberra [1].", "According to a web search, it's Canberra."),
        ("See web: https://example.org/au for more.", "See for more."),
        ("**Casual leave** is `12` days.", "Casual leave is 12 days."),
        ("The acme_policy.pdf document lists three plans [1].", "The acme policy document lists three plans."),
        ("(1) The location is Mumbai. (2) The days aren't specified [1].", "The location is Mumbai. The days aren't specified."),
        ("As section 3(1) says, notice is 30 days.", "As section 3(1) says, notice is 30 days."),
    ],
)
def test_answers_are_made_speakable(written, spoken):
    assert speakable(written) == spoken


def test_sentences_split_on_end_punctuation_only():
    text = "First point. Second point! Is it 3.5 days? Yes."
    assert split_sentences(text) == ["First point.", "Second point!", "Is it 3.5 days?", "Yes."]


def test_streamed_tokens_come_out_as_whole_sentences():
    buffer = SentenceBuffer()
    out = []
    for token in ["Canberra", " is", " the capital.", " It", " was chosen", " in 1908.", " More"]:
        out += buffer.feed(token)
    assert out == ["Canberra is the capital.", "It was chosen in 1908."]
    assert buffer.flush() == ["More"]
    assert buffer.flush() == []


@pytest.mark.parametrize(
    ("reply", "decision"),
    [
        ("Yes", True),
        ("yeah go ahead", True),
        ("Sure.", True),
        ("haan, search the web", True),
        ("please do", True),
        ("okay, go ahead", True),
        ("Okay.", None),  # an acknowledgement, not consent: ask for yes or no
        ("Okay. Got it. Thanks.", None),
        ("No", False),
        ("no thanks", False),
        ("not now", False),
        ("nahi", False),
        ("don't search", False),
        ("hmm what was the question", None),
        ("no problem, go ahead", None),  # mixed -> unclear, re-ask (fails closed)
        ("", None),
    ],
)
def test_spoken_yes_no_fails_closed(reply, decision):
    assert parse_yes_no(reply) is decision


def test_lists_and_rupees_are_spoken_as_sentences():
    """Seen live: a salary breakdown came back as a Markdown list with "₹"."""
    written = (
        "The salary components are:\n\n"
        "1. House Rent Allowance (HRA) - ₹4,200 per month\n"
        "2. Food Card - ₹750 per month\n\n"
        "These total ₹4,950 per month. [1][2]"
    )
    assert split_sentences(speakable(written)) == [
        "The salary components are: House Rent Allowance (HRA) - rupees 4,200 per month.",
        "Food Card - rupees 750 per month.",
        "These total rupees 4,950 per month.",
    ]


@pytest.mark.parametrize(
    ("said", "goodbye"),
    [
        ("Okay. Bye.", True),
        ("That will be all. Thank you.", True),
        ("Okay. Got it. Yeah. That's it.", True),
        ("Quit.", True),
        ("Great.", False),  # small talk, not a goodbye
        ("Tell me the exit clause", False),  # "exit" inside a question
        ("Is that it?", False),
        ("Okay. So can you tell me the notice period?", False),
    ],
)
def test_goodbyes_are_recognised_without_swallowing_questions(said, goodbye):
    assert is_goodbye(said) is goodbye


@pytest.mark.parametrize(
    ("reply", "question"),
    [
        ("Uh, no. No. You can answer me this. Uh, can I freelance on weekends?",
         "You can answer me this. Uh, can I freelance on weekends?"),
        ("What happens if I do not cancel the plan before renewal?",
         "What happens if I do not cancel the plan before renewal?"),
        ("Yeah. You can search the web what the refund rules are.",
         "You can search the web what the refund rules are."),
        ("yes please go ahead and do that", None),
        ("no thanks, not right now", None),
        ("hmm maybe later", None),
        ("Not now, I'm busy", None),
    ],
)
def test_a_gate_reply_that_carries_a_question_is_that_question(reply, question):
    """Live: the question inside "no ... can I freelance?" was lost, and a
    question containing "not" was taken as a decline."""
    assert gate_reply_question(reply) == question


@pytest.mark.parametrize(
    ("spoken", "searched"),
    [
        ("Okay. So, uh, I want to know, like, what happens if I, uh, cancel early?",
         "What happens if I cancel early?"),
        ("Um, what is the notice period?", "What is the notice period?"),
        ("So I'm like, I want to know that what the bonus is", "What the bonus is"),
        ("What does it look like?", "What does it look like?"),  # "like" as a real word stays
        ("Okay.", "Okay."),  # nothing left: keep what was said
    ],
)
def test_spoken_questions_are_cleaned_for_search(spoken, searched):
    assert clean_spoken(spoken) == searched
