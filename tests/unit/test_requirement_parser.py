from typing import NoReturn

import pytest

from application_agent.adapters.llm.fake_provider import FakeLLMProvider
from application_agent.domain import RequirementCategory, RequirementObligation
from application_agent.errors import InvalidStructuredOutputError, ModelUnavailableError
from application_agent.requirement_parser import RequirementParser, segment_job_text

JOB_TEXT = """Senior Data Engineer

Your profile
- At least 3 years of Python and AWS experience.
- Ideally, you know cloud platforms.
"""


def _requirement(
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
        "required_years": 3 if "3 years" in description else None,
        "mentioned_technologies": ["Python", "AWS"] if "Python" in description else [],
        "constraints": [],
        "ambiguity_notes": [],
    }


def _response() -> dict[str, object]:
    return {
        "title": "Senior Data Engineer",
        "company": "Data GmbH",
        "ambiguities": [],
        "requirements": [
            _requirement("At least 3 years of Python and AWS experience", "seg_003"),
            _requirement(
                "Cloud platform experience",
                "seg_004",
                category="EXPERIENCE",
                obligation="PREFERENCE",
            ),
        ],
    }


def test_segment_realistic_advertisement_on_non_empty_lines() -> None:
    segments = segment_job_text(JOB_TEXT)

    assert [(segment.segment_id, segment.text) for segment in segments] == [
        ("seg_001", "Senior Data Engineer"),
        ("seg_002", "Your profile"),
        ("seg_003", "- At least 3 years of Python and AWS experience."),
        ("seg_004", "- Ideally, you know cloud platforms."),
    ]
    assert len({segment.segment_id for segment in segments}) == len(segments)


def test_parser_maps_multiple_requirements_and_deterministic_ids() -> None:
    result = RequirementParser(FakeLLMProvider(_response())).parse(JOB_TEXT)

    assert [item.requirement_id for item in result.parsed_requirements] == [
        "req_001",
        "req_002",
    ]
    assert result.metadata["source_segment_ids"] == ["seg_003", "seg_004"]


def test_multiple_requirements_may_reference_same_segment() -> None:
    response = _response()
    response["requirements"] = [
        _requirement("Python experience", "seg_003"),
        _requirement("AWS experience", "seg_003"),
    ]

    result = RequirementParser(FakeLLMProvider(response)).parse(JOB_TEXT)

    assert len(result.parsed_requirements) == 2
    assert {item.source_text for item in result.parsed_requirements} == {
        "- At least 3 years of Python and AWS experience."
    }


def test_independent_tasks_from_one_segment_remain_separate() -> None:
    response = _response()
    response["requirements"] = [
        _requirement(
            "Build data infrastructure",
            "seg_003",
            category="RESPONSIBILITY",
            obligation="RESPONSIBILITY",
        ),
        _requirement(
            "Create data analyses",
            "seg_003",
            category="RESPONSIBILITY",
            obligation="RESPONSIBILITY",
        ),
    ]

    result = RequirementParser(FakeLLMProvider(response)).parse(JOB_TEXT)

    assert [item.description for item in result.parsed_requirements] == [
        "Build data infrastructure",
        "Create data analyses",
    ]


def test_source_text_is_copied_exactly_from_original_segment() -> None:
    requirement = (
        RequirementParser(FakeLLMProvider(_response())).parse(JOB_TEXT).parsed_requirements[0]
    )

    assert requirement.source_text == "- At least 3 years of Python and AWS experience."
    assert requirement.required_years == 3
    assert requirement.mentioned_technologies == ["Python", "AWS"]


def test_unknown_source_segment_id_is_rejected() -> None:
    response = _response()
    response["requirements"] = [_requirement("Invented source", "seg_999")]

    with pytest.raises(InvalidStructuredOutputError, match="seg_999"):
        RequirementParser(FakeLLMProvider(response)).parse(JOB_TEXT)


def test_existing_categories_and_obligations_are_preserved() -> None:
    result = RequirementParser(FakeLLMProvider(_response())).parse(JOB_TEXT)

    assert result.parsed_requirements[0].category is RequirementCategory.TECHNOLOGY
    assert result.parsed_requirements[0].obligation is RequirementObligation.MUST
    assert result.parsed_requirements[1].obligation is RequirementObligation.PREFERENCE


@pytest.mark.parametrize(
    ("obligation", "expected_importance"),
    [
        ("MUST", 1.0),
        ("STRONG_PREFERENCE", 0.75),
        ("PREFERENCE", 0.5),
        ("RESPONSIBILITY", 0.75),
        ("INFORMATIONAL", 0.25),
    ],
)
def test_importance_is_derived_deterministically(
    obligation: str, expected_importance: float
) -> None:
    response = _response()
    response["requirements"] = [_requirement("Requirement", "seg_003", obligation=obligation)]

    requirement = (
        RequirementParser(FakeLLMProvider(response)).parse(JOB_TEXT).parsed_requirements[0]
    )

    assert requirement.importance == expected_importance


def test_responsibility_must_preference_and_neutral_optional_fields() -> None:
    response = _response()
    response["requirements"] = [
        _requirement(
            "Build pipelines", "seg_003", category="RESPONSIBILITY", obligation="RESPONSIBILITY"
        ),
        _requirement("Python experience", "seg_003", category="EXPERIENCE", obligation="MUST"),
        _requirement(
            "Nice to have cloud knowledge",
            "seg_004",
            category="EXPERIENCE",
            obligation="PREFERENCE",
        ),
    ]

    requirements = RequirementParser(FakeLLMProvider(response)).parse(JOB_TEXT).parsed_requirements

    assert [item.obligation for item in requirements] == [
        RequirementObligation.RESPONSIBILITY,
        RequirementObligation.MUST,
        RequirementObligation.PREFERENCE,
    ]
    assert all(item.constraints == [] for item in requirements)
    assert all(item.ambiguity_notes == [] for item in requirements)


def test_responsibility_category_deterministically_corrects_obligation() -> None:
    response = _response()
    response["requirements"] = [
        _requirement(
            "Build data infrastructure",
            "seg_003",
            category="RESPONSIBILITY",
            obligation="MUST",
        )
    ]

    requirement = (
        RequirementParser(FakeLLMProvider(response)).parse(JOB_TEXT).parsed_requirements[0]
    )

    assert requirement.obligation is RequirementObligation.RESPONSIBILITY
    assert requirement.importance == 0.75


def test_two_explicit_year_requirements_from_same_segment_are_preserved() -> None:
    response = _response()
    first = _requirement("Around 8 years architecture experience", "seg_003", category="EXPERIENCE")
    second = _requirement(
        "At least 4 years AI architecture experience", "seg_003", category="EXPERIENCE"
    )
    first["required_years"] = 8
    second["required_years"] = 4
    response["requirements"] = [first, second]

    result = RequirementParser(FakeLLMProvider(response)).parse(JOB_TEXT)

    assert [item.required_years for item in result.parsed_requirements] == [8, 4]


class FailingProvider:
    def generate_structured(self, **kwargs: object) -> NoReturn:
        raise ModelUnavailableError("provider unavailable")


def test_provider_error_is_passed_through() -> None:
    with pytest.raises(ModelUnavailableError, match="provider unavailable"):
        RequirementParser(FailingProvider()).parse("Anzeige")


def test_invalid_structured_output_is_mapped_to_provider_error() -> None:
    with pytest.raises(InvalidStructuredOutputError) as error_info:
        RequirementParser(FakeLLMProvider({"requirements": []})).parse(
            "Anzeige", job_id="job-diagnostic"
        )

    assert "stage=requirement_parser" in str(error_info.value)
    assert "job_id=job-diagnostic" in str(error_info.value)
    assert error_info.value.__cause__ is not None


class InvalidOutputProvider:
    def __init__(self) -> None:
        self.error = InvalidStructuredOutputError(
            "provider structured output failed",
            diagnostics={"response_text_length": 123},
        )

    def generate_structured(self, **kwargs: object) -> NoReturn:
        raise self.error


def test_parser_adds_context_and_preserves_provider_error_chain() -> None:
    provider = InvalidOutputProvider()

    with pytest.raises(InvalidStructuredOutputError) as error_info:
        RequirementParser(provider).parse("Anzeige", job_id="job-42")

    assert "stage=requirement_parser job_id=job-42" in str(error_info.value)
    assert error_info.value.__cause__ is provider.error
    assert error_info.value.diagnostics == {"response_text_length": 123}


def test_parser_has_no_candidate_profile_dependency() -> None:
    assert "CandidateProfile" not in repr(RequirementParser.parse.__annotations__)
