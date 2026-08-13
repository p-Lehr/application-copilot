from application_agent.retrieval.text import aliases_in_text, extract_keywords, normalize_text


def test_normalize_text_handles_case_punctuation_and_german_characters() -> None:
    assert normalize_text("  KÜNSTLICHE-Intelligenz! ") == "kuenstliche intelligenz"


def test_aliases_are_bilingual_and_testable() -> None:
    assert aliases_in_text("Erfahrung mit KI") == {"artificial intelligence": frozenset({"ki"})}
    assert aliases_in_text("Artificial Intelligence systems") == {
        "artificial intelligence": frozenset({"artificial intelligence"})
    }


def test_keywords_remove_small_baseline_stopwords() -> None:
    assert extract_keywords("Experience with scalable pipelines") == frozenset(
        {"scalable", "pipelines"}
    )
