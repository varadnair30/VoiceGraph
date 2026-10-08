"""Stage 6 tests — keyterms: the documents' own vocabulary, for speech recognition."""

from app.voice.keyterms import extract_keyterms, merge_keyterms

TEXTS = [
    "Dear Asha Rao, Acme is pleased to offer you a role. Your CTC is listed in Annexure 1. "
    "The Company may relocate you to Pune.",
    "You will attend Xcelerate training at Acme. The company provides PF benefits. Training starts in Pune. "
    "Xcelerate is mandatory.",
    "Asha Rao must serve notice. CTC includes PF. Annexure 1 mentions LangGraph and LangGraph. "
    "The Company reserves the right to change the PDF format. The PDF is final.",
]


def test_names_acronyms_and_odd_spellings_are_keyterms():
    terms = extract_keyterms(TEXTS)
    for term in ("Asha", "Rao", "CTC", "PF", "Xcelerate", "Pune", "LangGraph", "Annexure", "Acme"):
        assert term in terms


def test_ordinary_words_are_not_keyterms():
    """"Company"/"Training" also appear in lower case; "The" is grammar;
    "PDF" is formatting; a term seen once isn't one."""
    terms = extract_keyterms(TEXTS)
    for word in ("Company", "Training", "The", "PDF", "Dear", "Your"):
        assert word not in terms
    assert extract_keyterms(["Only Once here."]) == []


def test_own_keyterms_come_first_and_duplicates_are_dropped():
    merged = merge_keyterms("Tavily, ctc ,", ["CTC", "PF"], limit=3)
    assert merged == ["Tavily", "ctc", "PF"]


def test_the_limit_never_drops_your_own_terms():
    assert merge_keyterms("A1,B2,C3", ["X", "Y"], limit=2) == ["A1", "B2", "C3"]
