from application_agent.domain.enums import RequirementCategory, RequirementObligation
from application_agent.domain.models import JobRequirement
from application_agent.requirement_embedding_text import RequirementEmbeddingTextBuilder


def _requirement(**changes: object) -> JobRequirement:
    values: dict[str, object] = {
        "requirement_id": "internal-req-1",
        "description": "Experience with cloud data pipelines",
        "normalized_name": "Cloud Data Pipelines",
        "category": RequirementCategory.TECHNOLOGY,
        "obligation": RequirementObligation.MUST,
        "importance": 1.0,
        "source_text": "Private original advertisement text",
        "mentioned_technologies": ["AWS", "PySpark"],
    }
    values.update(changes)
    return JobRequirement.model_validate(values)


def test_builds_complete_deterministic_text() -> None:
    requirement = _requirement()
    builder = RequirementEmbeddingTextBuilder()
    expected = "\n".join(
        [
            "Requirement: Experience with cloud data pipelines",
            "Normalized name: Cloud Data Pipelines",
            "Technologies: AWS, PySpark",
        ]
    )

    assert builder.build(requirement) == expected
    assert builder.build(requirement) == expected


def test_omits_empty_list_and_private_fields() -> None:
    text = RequirementEmbeddingTextBuilder().build(_requirement(mentioned_technologies=[]))

    assert text == "\n".join(
        [
            "Requirement: Experience with cloud data pipelines",
            "Normalized name: Cloud Data Pipelines",
        ]
    )
    assert "None" not in text
    assert "internal-req-1" not in text
    assert "Private original advertisement text" not in text
    assert "MUST" not in text
