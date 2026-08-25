from application_agent.prompts.requirement_source_extraction import (
    PROMPT_VERSION,
    REQUIREMENT_SOURCE_EXTRACTION_SYSTEM_PROMPT,
    build_requirement_source_extraction_user_prompt,
)


def test_source_prompt_version_and_high_recall_discovery_scope() -> None:
    prompt = REQUIREMENT_SOURCE_EXTRACTION_SYSTEM_PROMPT
    compact_prompt = " ".join(prompt.split())

    assert PROMPT_VERSION == "requirement-source-extraction-v1"
    assert "hoher Recall-Orientierung" in prompt
    assert "mindestens eine fachlich bewertbare Anforderung" in compact_prompt
    assert "Im Zweifel" in prompt


def test_source_prompt_only_discovers_existing_ids() -> None:
    prompt = REQUIREMENT_SOURCE_EXTRACTION_SYSTEM_PROMPT

    assert "Atomisiere, kategorisiere und normalisiere keine Requirements" in prompt
    assert "keine Source-Texte" in prompt
    assert "tatsächlich im Input vorhandene source_segment_ids" in prompt
    assert "Keine IDs erfinden" in prompt


def test_source_user_prompt_contains_ids_and_text() -> None:
    prompt = build_requirement_source_extraction_user_prompt(
        [("seg_001", "Heading"), ("seg_002", "Strong Python")]
    )

    assert "seg_001: Heading" in prompt
    assert "seg_002: Strong Python" in prompt
