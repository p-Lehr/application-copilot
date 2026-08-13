from application_agent.prompts.requirement_extraction import (
    PROMPT_VERSION,
    REQUIREMENT_EXTRACTION_SYSTEM_PROMPT,
    build_requirement_extraction_user_prompt,
)


def test_prompt_requires_existing_segment_id_for_every_requirement() -> None:
    prompt = REQUIREMENT_EXTRACTION_SYSTEM_PROMPT
    compact_prompt = " ".join(prompt.split())

    assert "genau eine existierende source_segment_id" in prompt
    assert "Erfinde keine Segment-IDs" in prompt
    assert "mehrere Requirements dieselbe source_segment_id" in compact_prompt


def test_prompt_forbids_candidate_assessment_and_non_schema_output() -> None:
    prompt = REQUIREMENT_EXTRACTION_SYSTEM_PROMPT

    assert "keine Kandidatenbewertung" in prompt
    assert "keine anforderungen aus branchenwissen" in prompt.lower()
    assert "ausschließlich mit Daten entsprechend dem angeforderten JSON-Schema" in prompt


def test_prompt_separates_tasks_and_obligation_meanings() -> None:
    compact_prompt = " ".join(REQUIREMENT_EXTRACTION_SYSTEM_PROMPT.split())

    assert "Jede fachlich eigenständige Aufgabe" in compact_prompt
    assert "Fasse eigenständige Requirements nicht zusammen" in compact_prompt
    assert (
        "category RESPONSIBILITY erhält normalerweise obligation RESPONSIBILITY" in compact_prompt
    )
    assert "MUST = notwendige Qualifikation" in compact_prompt
    assert "nice to have" in compact_prompt
    assert "Prüfe jedes Segment einzeln" in compact_prompt
    assert "Datenmodellierung und -integration" in compact_prompt


def test_prompt_excludes_headings_marketing_benefits_and_ctas() -> None:
    prompt = REQUIREMENT_EXTRACTION_SYSTEM_PROMPT

    assert "Abschnittsüberschriften" in prompt
    assert "Arbeitgeberwerbung" in prompt
    assert "Benefits ohne relevante Arbeitsbedingung" in prompt
    assert "Bewerbungsaufforderungen" in prompt
    assert "Unternehmensslogans" in prompt


def test_prompt_constrains_years_constraints_ambiguities_and_company() -> None:
    compact_prompt = " ".join(REQUIREMENT_EXTRACTION_SYSTEM_PROMPT.split())

    assert "mehrere unterschiedliche konkrete Jahresangaben" in compact_prompt
    assert 'keine Zahl aus "several years"' in compact_prompt
    assert "Im Zweifel bleibt constraints leer" in compact_prompt
    assert "Im Zweifel bleibt ambiguity_notes leer" in compact_prompt
    assert "Stellenüberschrift, Einleitung oder Arbeitgeberbeschreibung" in compact_prompt


def test_user_prompt_contains_segment_ids_and_text() -> None:
    prompt = build_requirement_extraction_user_prompt(
        [("seg_001", "Python experience"), ("seg_002", "AWS knowledge")]
    )

    assert "seg_001: Python experience" in prompt
    assert "seg_002: AWS knowledge" in prompt
    assert PROMPT_VERSION == "requirement-extraction-v4"
