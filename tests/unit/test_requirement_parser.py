from typing import NoReturn, TypeVar

import pytest
from pydantic import BaseModel

from application_agent.domain import RequirementCategory, RequirementObligation
from application_agent.errors import (
    InvalidStructuredOutputError,
    ModelUnavailableError,
    NoRequirementsExtractedError,
)
from application_agent.requirement_parser import (
    RequirementParser,
    RequirementSourceExtractionResult,
    segment_job_text,
)

OutputT = TypeVar("OutputT", bound=BaseModel)

JOB_TEXT = """Senior Data Engineer

Your profile
- Strong Python and SQL
- Build and operate automated workflows
"""


def _draft(
    description: str,
    source_segment_id: str,
    *,
    category: str = "TECHNOLOGY",
    obligation: str = "MUST",
) -> dict[str, object]:
    return {
        "description": description,
        "source_segment_id": source_segment_id,
        "normalized_name": description.lower(),
        "category": category,
        "obligation": obligation,
        "required_years": None,
        "mentioned_technologies": [description] if category == "TECHNOLOGY" else [],
        "constraints": [],
        "ambiguity_notes": [],
    }


def _source(ids: list[str], *, company: str | None = "Data GmbH") -> dict[str, object]:
    return {
        "title": "Senior Data Engineer",
        "company": company,
        "source_segment_ids": ids,
    }


def _atomic(*requirements: dict[str, object]) -> dict[str, object]:
    return {"requirements": list(requirements)}


class SequentialProvider:
    def __init__(self, *responses: dict[str, object] | Exception) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[OutputT],
    ) -> OutputT:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "output_schema": output_schema,
            }
        )
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return output_schema.model_validate(response)


class AutoBatchProvider:
    def __init__(self, source_ids: list[str]) -> None:
        self.source_ids = source_ids
        self.calls: list[type[BaseModel]] = []

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[OutputT],
    ) -> OutputT:
        del system_prompt
        self.calls.append(output_schema)
        if output_schema is RequirementSourceExtractionResult:
            return output_schema.model_validate(_source(self.source_ids))
        ids = [segment_id for segment_id in self.source_ids if segment_id in user_prompt]
        return output_schema.model_validate(
            _atomic(*(_draft(f"Requirement {item}", item) for item in ids))
        )


def test_segment_realistic_advertisement_on_non_empty_lines() -> None:
    segments = segment_job_text(JOB_TEXT)

    assert [(segment.segment_id, segment.text) for segment in segments] == [
        ("seg_001", "Senior Data Engineer"),
        ("seg_002", "Your profile"),
        ("seg_003", "- Strong Python and SQL"),
        ("seg_004", "- Build and operate automated workflows"),
    ]


def test_source_ids_are_deduplicated_and_restored_to_original_order() -> None:
    provider = SequentialProvider(
        _source(["seg_004", "seg_003", "seg_004"]),
        _atomic(
            _draft("Python", "seg_003"),
            _draft("SQL", "seg_003"),
            _draft("Build workflows", "seg_004", category="RESPONSIBILITY"),
        ),
    )

    result = RequirementParser(provider).parse(JOB_TEXT)

    assert result.metadata["source_segment_ids"] == ["seg_003", "seg_003", "seg_004"]
    assert [item.description for item in result.parsed_requirements] == [
        "Python",
        "SQL",
        "Build workflows",
    ]
    assert result.company == "Data GmbH"


def test_stage_one_rejects_unknown_source_id() -> None:
    with pytest.raises(InvalidStructuredOutputError, match="seg_999"):
        RequirementParser(SequentialProvider(_source(["seg_999"]))).parse(JOB_TEXT)


def test_no_discovered_sources_skips_stage_two_and_raises() -> None:
    provider = SequentialProvider(_source([]))

    with pytest.raises(NoRequirementsExtractedError):
        RequirementParser(provider).parse(JOB_TEXT)

    assert len(provider.calls) == 1


@pytest.mark.parametrize(
    ("source_count", "expected_stage_two_calls"),
    [(1, 1), (5, 1), (6, 2), (12, 3)],
)
def test_stage_two_batches_sources(source_count: int, expected_stage_two_calls: int) -> None:
    job_text = "\n".join(f"Source {index}" for index in range(1, source_count + 1))
    source_ids = [f"seg_{index:03d}" for index in range(1, source_count + 1)]
    provider = AutoBatchProvider(source_ids)

    result = RequirementParser(provider, batch_size=5).parse(job_text)

    assert len(provider.calls) == 1 + expected_stage_two_calls
    assert len(result.parsed_requirements) == source_count


def test_atomic_requirements_get_exact_source_text_and_global_ids() -> None:
    provider = SequentialProvider(
        _source(["seg_003", "seg_004"]),
        _atomic(_draft("Python", "seg_003"), _draft("SQL", "seg_003")),
        _atomic(
            _draft("Build automated workflows", "seg_004", category="RESPONSIBILITY"),
            _draft("Operate automated workflows", "seg_004", category="RESPONSIBILITY"),
        ),
    )

    result = RequirementParser(provider, batch_size=1).parse(JOB_TEXT)

    assert [item.requirement_id for item in result.parsed_requirements] == [
        "req_001",
        "req_002",
        "req_003",
        "req_004",
    ]
    assert [item.source_text for item in result.parsed_requirements] == [
        "- Strong Python and SQL",
        "- Strong Python and SQL",
        "- Build and operate automated workflows",
        "- Build and operate automated workflows",
    ]


def test_stage_two_rejects_id_outside_current_batch() -> None:
    provider = SequentialProvider(
        _source(["seg_003", "seg_004"]),
        _atomic(_draft("Wrong batch", "seg_004")),
    )

    with pytest.raises(InvalidStructuredOutputError, match="outside the current batch"):
        RequirementParser(provider, batch_size=1).parse(JOB_TEXT)


def test_conservative_dedupe_keeps_first_exact_normalized_requirement() -> None:
    provider = SequentialProvider(
        _source(["seg_003", "seg_004"]),
        _atomic(
            _draft("Python", "seg_003"),
            {**_draft("  PYTHON  ", "seg_004"), "normalized_name": "PYTHON"},
        ),
    )

    result = RequirementParser(provider).parse(JOB_TEXT)

    assert [item.description for item in result.parsed_requirements] == ["Python"]
    assert result.parsed_requirements[0].source_text == "- Strong Python and SQL"


def test_categories_obligations_and_importance_remain_compatible() -> None:
    provider = SequentialProvider(
        _source(["seg_003", "seg_004"]),
        _atomic(
            _draft("Python", "seg_003", obligation="MUST"),
            _draft(
                "Build workflows",
                "seg_004",
                category="RESPONSIBILITY",
                obligation="MUST",
            ),
        ),
    )

    requirements = RequirementParser(provider).parse(JOB_TEXT).parsed_requirements

    assert requirements[0].category is RequirementCategory.TECHNOLOGY
    assert requirements[0].obligation is RequirementObligation.MUST
    assert requirements[0].importance == 1.0
    assert requirements[1].obligation is RequirementObligation.RESPONSIBILITY
    assert requirements[1].importance == 0.75


def test_metadata_describes_two_stage_strategy() -> None:
    provider = SequentialProvider(_source(["seg_003"]), _atomic(_draft("Python", "seg_003")))

    metadata = RequirementParser(provider, batch_size=5).parse(JOB_TEXT).metadata

    assert metadata["parser_strategy"] == "two-stage-batched-v1"
    assert metadata["source_prompt_version"] == "requirement-source-extraction-v1.1"
    assert metadata["atomic_prompt_version"] == "atomic-requirement-extraction-v1.0"
    assert metadata["requirement_parser_batch_size"] == 5


def test_invalid_batch_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        RequirementParser(SequentialProvider(), batch_size=0)


class FailingProvider:
    def generate_structured(self, **kwargs: object) -> NoReturn:
        raise ModelUnavailableError("provider unavailable")


def test_provider_error_is_passed_through() -> None:
    with pytest.raises(ModelUnavailableError, match="provider unavailable"):
        RequirementParser(FailingProvider()).parse("Anzeige")


def test_failed_later_batch_fails_the_complete_parse() -> None:
    provider = SequentialProvider(
        _source(["seg_003", "seg_004"]),
        _atomic(_draft("Python", "seg_003")),
        InvalidStructuredOutputError("second batch failed"),
    )

    with pytest.raises(InvalidStructuredOutputError, match="second batch failed"):
        RequirementParser(provider, batch_size=1).parse(JOB_TEXT)


def test_validation_error_is_mapped_with_parser_context() -> None:
    provider = SequentialProvider({"source_segment_ids": ["seg_003"]})

    with pytest.raises(InvalidStructuredOutputError) as error_info:
        RequirementParser(provider).parse(JOB_TEXT, job_id="job-diagnostic")

    assert "stage=requirement_parser job_id=job-diagnostic" in str(error_info.value)
    assert error_info.value.__cause__ is not None


def test_parser_has_no_candidate_profile_dependency() -> None:
    assert "CandidateProfile" not in repr(RequirementParser.parse.__annotations__)
