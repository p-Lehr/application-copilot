from application_agent.domain.enums import VerificationStatus
from application_agent.domain.models import ExperienceEvidence
from application_agent.evidence_embedding_text import EvidenceEmbeddingTextBuilder


def _evidence(**changes: object) -> ExperienceEvidence:
    values: dict[str, object] = {
        "evidence_id": "internal-ev-1",
        "claim": "Optimized AWS Glue pipelines",
        "context": "Automotive data processing",
        "technologies": ["AWS Glue", "Python", "PySpark"],
        "responsibilities": ["Development", "Optimization"],
        "measurable_result": "Reduced runtime by 20 hours per week",
        "source_reference": "private-profile.json",
        "verification_status": VerificationStatus.VERIFIED,
    }
    values.update(changes)
    return ExperienceEvidence.model_validate(values)


def test_builds_complete_stable_text_in_declared_order() -> None:
    evidence = _evidence()
    builder = EvidenceEmbeddingTextBuilder()
    expected = "\n".join(
        [
            "Claim: Optimized AWS Glue pipelines",
            "Context: Automotive data processing",
            "Technologies: AWS Glue, Python, PySpark",
            "Responsibilities: Development, Optimization",
            "Result: Reduced runtime by 20 hours per week",
        ]
    )

    assert builder.build(evidence) == expected
    assert builder.build(evidence) == expected


def test_omits_empty_optional_fields_and_internal_metadata() -> None:
    text = EvidenceEmbeddingTextBuilder().build(
        _evidence(technologies=[], responsibilities=[], measurable_result=None)
    )

    assert text == "Claim: Optimized AWS Glue pipelines\nContext: Automotive data processing"
    assert "None" not in text
    assert "internal-ev-1" not in text
    assert "private-profile.json" not in text
    assert "VERIFIED" not in text
