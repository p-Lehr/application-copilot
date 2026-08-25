from application_agent.prompts.requirement_extraction import (
    PROMPT_VERSION,
    REQUIREMENT_EXTRACTION_SYSTEM_PROMPT,
    build_requirement_extraction_user_prompt,
)


def test_prompt_requires_existing_segment_id_for_every_requirement() -> None:
    prompt = REQUIREMENT_EXTRACTION_SYSTEM_PROMPT
    compact_prompt = " ".join(prompt.split())

    assert "source_segment_id: genau eine existierende, unveränderte ID" in compact_prompt
    assert "keine IDs erfinden" in compact_prompt
    assert "dieselbe source_segment_id darf mehrfach verwendet werden" in compact_prompt


def test_prompt_forbids_candidate_assessment_and_non_schema_output() -> None:
    prompt = REQUIREMENT_EXTRACTION_SYSTEM_PROMPT

    assert "Keine Kandidatenbewertung" in prompt
    assert "erfinde nichts" in prompt.lower()
    assert "ausschließlich mit Daten gemäß angefordertem JSON-Schema" in prompt


def test_prompt_separates_tasks_and_obligation_meanings() -> None:
    compact_prompt = " ".join(REQUIREMENT_EXTRACTION_SYSTEM_PROMPT.split())

    assert "genau einen fachlich unabhängig prüfbaren Inhalt" in compact_prompt
    assert (
        "Kann ein Teil erfüllt sein, während ein anderer Teil nicht erfüllt ist?" in compact_prompt
    )
    assert "Prüfe jedes erkannte Requirement rekursiv" in compact_prompt
    assert "category RESPONSIBILITY normalerweise obligation RESPONSIBILITY" in compact_prompt
    assert "MUST: notwendige Qualifikation" in compact_prompt
    assert "nice to have" in compact_prompt
    assert "Prüfe Fließtext und Listen vollständig" in compact_prompt


def test_prompt_prevents_mechanical_over_atomization() -> None:
    compact_prompt = " ".join(REQUIREMENT_EXTRACTION_SYSTEM_PROMPT.split())

    assert "Splitte nicht mechanisch nach Syntax" in compact_prompt
    assert '"Kafka or RabbitMQ" => 1 TECHNOLOGY' in compact_prompt
    assert "Beispiele eines Oberbegriffs" in compact_prompt
    assert "Keine Cross-Products" in compact_prompt
    assert "nicht 6" in compact_prompt
    assert "So atomar wie fachlich nötig" in compact_prompt


def test_prompt_defines_categories_by_primary_meaning() -> None:
    compact_prompt = " ".join(REQUIREMENT_EXTRACTION_SYSTEM_PROMPT.split())

    assert "primäre fachliche Aussage" in compact_prompt
    assert '"Ensure regulatory compliance" => RESPONSIBILITY' in compact_prompt
    assert '"Knowledge of regulatory compliance" => DOMAIN_KNOWLEDGE' in compact_prompt
    assert '"Experience with Kubernetes" => TECHNOLOGY' in compact_prompt
    assert '"Three years operating production ML systems" => EXPERIENCE' in compact_prompt
    assert "EDUCATION: formale Ausbildung" in compact_prompt
    assert "SOFT_SKILL: persönliche/zwischenmenschliche Fähigkeit" in compact_prompt
    assert "LANGUAGE: Sprachkenntnis/-niveau" in compact_prompt


def test_prompt_deduplicates_intros_only_after_checking_all_segments() -> None:
    compact_prompt = " ".join(REQUIREMENT_EXTRACTION_SYSTEM_PROMPT.split())

    assert "vollständiger Prüfung aller Segmente semantisch deduplizieren" in compact_prompt
    assert "spezifische Aufgabe/Profilanforderung statt allgemeiner" in compact_prompt
    assert "Konkreten Fließtext nicht wegen seiner Form verwerfen" in compact_prompt


def test_prompt_requires_internal_completeness_check_without_reasoning_output() -> None:
    compact_prompt = " ".join(REQUIREMENT_EXTRACTION_SYSTEM_PROMPT.split())

    assert "INTERNER CHECK VOR AUSGABE" in compact_prompt
    assert "Keine Alternativen oder Beispiele versehentlich gesplittet" in compact_prompt
    assert "Kategorie und Obligation korrekt" in compact_prompt
    assert "Keine interne Prüfung oder Chain-of-Thought" in compact_prompt


def test_prompt_preserves_source_language_without_translation() -> None:
    compact_prompt = " ".join(REQUIREMENT_EXTRACTION_SYSTEM_PROMPT.split())

    assert (
        "description und normalized_name: Sprache der konkreten Quellanforderung" in compact_prompt
    )
    assert "nicht übersetzen" in compact_prompt
    assert "technische Eigennamen/Fachbegriffe unverändert" in compact_prompt
    assert "normalized_name darf normalisieren" in compact_prompt


def test_prompt_excludes_benchmark_near_v5_examples() -> None:
    prompt = REQUIREMENT_EXTRACTION_SYSTEM_PROMPT

    forbidden_examples = (
        "Konzeption, Entwicklung und Skalierung von AI-Lösungen",
        "Aufbau und Optimierung von MLOps-Pipelines",
        "Sehr gute Kenntnisse in Python und SQL",
        "Robustheit, Fairness, Compliance und Security sicherstellen",
        "Deutsch C1 und gutes Englisch",
    )

    for example in forbidden_examples:
        assert example not in prompt


def test_prompt_excludes_headings_marketing_benefits_and_ctas() -> None:
    prompt = REQUIREMENT_EXTRACTION_SYSTEM_PROMPT
    compact_prompt = " ".join(prompt.split())

    assert "Abschnittsüberschriften" in prompt
    assert "Arbeitgeberwerbung" in prompt
    assert "Benefits ohne relevante Arbeitsbedingung" in compact_prompt
    assert "Bewerbungsaufforderungen" in prompt
    assert "Slogans" in prompt


def test_prompt_constrains_years_constraints_ambiguities_and_company() -> None:
    compact_prompt = " ".join(REQUIREMENT_EXTRACTION_SYSTEM_PROMPT.split())

    assert "unterschiedlichen Zahlen je eigenständiger Erfahrungsanforderung" in compact_prompt
    assert 'nichts aus "several years"' in compact_prompt
    assert "im Zweifel leer" in compact_prompt
    assert "Globale Unklarheiten gehören in ambiguities" in compact_prompt
    assert "Überschrift, Einleitung oder Arbeitgeberbeschreibung" in compact_prompt


def test_user_prompt_contains_segment_ids_and_text() -> None:
    prompt = build_requirement_extraction_user_prompt(
        [("seg_001", "Python experience"), ("seg_002", "AWS knowledge")]
    )

    assert "seg_001: Python experience" in prompt
    assert "seg_002: AWS knowledge" in prompt
    assert PROMPT_VERSION == "requirement-extraction-v6.1"
