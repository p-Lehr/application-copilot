from application_agent.prompts.requirement_source_extraction import (
    PROMPT_VERSION,
    REQUIREMENT_SOURCE_EXTRACTION_SYSTEM_PROMPT,
    build_requirement_source_extraction_user_prompt,
)


def test_source_prompt_version_and_high_recall_discovery_scope() -> None:
    prompt = REQUIREMENT_SOURCE_EXTRACTION_SYSTEM_PROMPT
    compact_prompt = " ".join(prompt.split())

    assert PROMPT_VERSION == "requirement-source-extraction-v1.1"
    assert "hoher Recall-Orientierung" in prompt
    assert "mindestens einen fachlich bewertbaren Inhalt" in compact_prompt
    assert "Im Zweifel" in prompt
    assert "Recall hat Vorrang vor Precision" in prompt


def test_source_prompt_includes_short_requirements_across_categories() -> None:
    prompt = REQUIREMENT_SOURCE_EXTRACTION_SYSTEM_PROMPT

    assert "Design internal reporting standards." in prompt
    assert "Experience with Rust and distributed systems." in prompt
    assert "Comfortable working independently." in prompt
    assert "Berlin or remote within Germany." in prompt
    assert "Full-time position." in prompt


def test_source_prompt_includes_descriptive_expectations_and_mixed_segments() -> None:
    prompt = " ".join(REQUIREMENT_SOURCE_EXTRACTION_SYSTEM_PROMPT.split())

    assert "expects everyone to review their own work" in prompt
    assert "You will own deployment decisions and review production incidents" in prompt
    assert "You will design optimisation services for our fleet" in prompt
    assert "Sobald ein bewertbarer Inhalt enthalten ist" in prompt


def test_source_prompt_excludes_only_pure_marketing_and_benefits() -> None:
    prompt = " ".join(REQUIREMENT_SOURCE_EXTRACTION_SYSTEM_PROMPT.split())

    assert "Nur Segmente ganz ohne bewertbaren Requirement-Inhalt ausschließen" in prompt
    assert '"We build the future of intelligent logistics." ist auszuschließen' in prompt
    assert '"Enjoy free lunch and a gym membership."' in prompt
    assert "reine Benefits" in prompt


def test_source_prompt_only_discovers_existing_ids() -> None:
    prompt = REQUIREMENT_SOURCE_EXTRACTION_SYSTEM_PROMPT
    compact_prompt = " ".join(prompt.split())

    assert "Nicht atomisieren, kategorisieren, Obligation bestimmen" in prompt
    assert "Requirements umformulieren" in prompt
    assert "source_text erzeugen" in compact_prompt
    assert "übersetzen oder deduplizieren" in prompt
    assert "tatsächlich im Input vorhandene source_segment_ids" in compact_prompt
    assert "keine IDs erfinden" in prompt


def test_source_user_prompt_contains_ids_and_text() -> None:
    prompt = build_requirement_source_extraction_user_prompt(
        [("seg_001", "Heading"), ("seg_002", "Strong Python")]
    )

    assert "seg_001: Heading" in prompt
    assert "seg_002: Strong Python" in prompt
