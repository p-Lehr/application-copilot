from application_agent.prompts.atomic_requirement_extraction import (
    ATOMIC_REQUIREMENT_EXTRACTION_SYSTEM_PROMPT,
    PROMPT_VERSION,
    build_atomic_requirement_extraction_user_prompt,
)


def test_atomic_prompt_version_and_recursive_atomization() -> None:
    prompt = " ".join(ATOMIC_REQUIREMENT_EXTRACTION_SYSTEM_PROMPT.split())

    assert PROMPT_VERSION == "atomic-requirement-extraction-v1.0"
    assert "fachlich unabhängig bewertbare" in prompt
    assert "Frage rekursiv" in prompt
    assert "Falls ja, splitten und erneut prüfen" in prompt


def test_atomic_prompt_prevents_over_atomization_and_cross_products() -> None:
    prompt = " ".join(ATOMIC_REQUIREMENT_EXTRACTION_SYSTEM_PROMPT.split())

    assert '"Kafka or RabbitMQ" bleibt eine Alternative' in prompt
    assert "bleibt ein Oberbegriff mit Beispielen" in prompt
    assert "Keine Cross-Products" in prompt
    assert "nicht sechs Requirements" in prompt


def test_atomic_prompt_defines_categories_obligations_and_source_language() -> None:
    prompt = " ".join(ATOMIC_REQUIREMENT_EXTRACTION_SYSTEM_PROMPT.split())

    assert '"Ensure regulatory compliance" ist RESPONSIBILITY' in prompt
    assert '"Knowledge of regulatory compliance" ist DOMAIN_KNOWLEDGE' in prompt
    assert '"Experience with Kubernetes" ist TECHNOLOGY' in prompt
    assert '"Three years operating production ML systems" ist EXPERIENCE' in prompt
    assert "Obligation nur" in prompt
    assert "MUST für Notwendiges" in prompt
    assert "description und normalized_name bleiben in der Sprache" in prompt
    assert "nicht übersetzen" in prompt


def test_atomic_prompt_requires_batch_source_id_and_omits_source_text() -> None:
    prompt = " ".join(ATOMIC_REQUIREMENT_EXTRACTION_SYSTEM_PROMPT.split())

    assert "source_segment_id aus dem aktuellen Batch" in prompt
    assert "source_text und requirement_id nicht ausgeben" in prompt


def test_atomic_user_prompt_contains_batch_ids_and_text() -> None:
    prompt = build_atomic_requirement_extraction_user_prompt([("seg_012", "Strong Python and SQL")])

    assert '"source_segment_id": "seg_012"' in prompt
    assert "Strong Python and SQL" in prompt
