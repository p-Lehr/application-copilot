import pytest

from application_agent.domain.enums import (
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import JobRequirement, RequirementMatch
from application_agent.errors import FitScoringValidationError
from application_agent.scoring import CATEGORY_COMPONENT, FitScorer, must_coverage


def requirement(
    requirement_id: str,
    *,
    category: RequirementCategory = RequirementCategory.TECHNOLOGY,
    importance: float = 1.0,
    obligation: RequirementObligation = RequirementObligation.MUST,
) -> JobRequirement:
    return JobRequirement(
        requirement_id=requirement_id,
        description=f"Requirement {requirement_id}",
        normalized_name=requirement_id,
        category=category,
        obligation=obligation,
        importance=importance,
        source_text=f"Source {requirement_id}",
    )


def match(
    requirement_id: str, status: VerificationStatus = VerificationStatus.VERIFIED
) -> RequirementMatch:
    evidence_ids = [] if status is VerificationStatus.UNSUPPORTED else ["ev-1"]
    return RequirementMatch(
        requirement_id=requirement_id,
        status=status,
        evidence_ids=evidence_ids,
        confidence=1.0,
        explanation="Test assessment",
        transfer_reasoning="Transfer is explicit"
        if status is VerificationStatus.INFERRED
        else None,
    )


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (VerificationStatus.VERIFIED, 100.0),
        (VerificationStatus.PARTIALLY_VERIFIED, 65.0),
        (VerificationStatus.INFERRED, 35.0),
        (VerificationStatus.UNSUPPORTED, 0.0),
        (VerificationStatus.CONFLICTING, 0.0),
    ],
)
def test_status_factors_produce_exact_scores(status: VerificationStatus, expected: float) -> None:
    result = FitScorer().score([requirement("req-1")], [match("req-1", status)])

    assert result.total_score == expected
    assert result.technical_score == expected


def test_importance_weights_multiple_requirements() -> None:
    requirements = [
        requirement("high", importance=1.0),
        requirement("low", importance=0.5),
    ]
    matches = [match("high"), match("low", VerificationStatus.UNSUPPORTED)]

    result = FitScorer().score(requirements, matches)

    assert result.total_score == 66.67


@pytest.mark.parametrize(
    ("category", "component"),
    [
        (RequirementCategory.TECHNOLOGY, "technical"),
        (RequirementCategory.DOMAIN_KNOWLEDGE, "technical"),
        (RequirementCategory.EDUCATION, "technical"),
        (RequirementCategory.EXPERIENCE, "experience"),
        (RequirementCategory.RESPONSIBILITY, "responsibility"),
        (RequirementCategory.SENIORITY, "responsibility"),
        (RequirementCategory.SOFT_SKILL, "responsibility"),
        (RequirementCategory.LANGUAGE, "constraint"),
        (RequirementCategory.LOCATION, "constraint"),
        (RequirementCategory.TRAVEL, "constraint"),
        (RequirementCategory.EMPLOYMENT_CONDITION, "constraint"),
    ],
)
def test_category_component_mapping(category: RequirementCategory, component: str) -> None:
    assert CATEGORY_COMPONENT[category] == component


def test_absent_components_are_renormalized() -> None:
    result = FitScorer().score(
        [requirement("req-1", category=RequirementCategory.EXPERIENCE)],
        [match("req-1", VerificationStatus.PARTIALLY_VERIFIED)],
    )

    assert result.total_score == 65.0
    assert result.calculation_details["renormalized_weights"] == {"experience": 1.0}


def test_rounding_happens_after_full_precision_calculation() -> None:
    requirements = [requirement(f"req-{index}") for index in range(3)]
    matches = [match("req-0"), match("req-1"), match("req-2", VerificationStatus.UNSUPPORTED)]

    result = FitScorer().score(requirements, matches)

    assert result.total_score == 66.67
    assert result.calculation_details["total_score_unrounded"] == pytest.approx(66.66666666666666)


def test_same_input_is_exactly_deterministic_and_details_reconstruct_total() -> None:
    requirements = [
        requirement("tech"),
        requirement("exp", category=RequirementCategory.EXPERIENCE),
    ]
    matches = [match("tech"), match("exp", VerificationStatus.PARTIALLY_VERIFIED)]
    scorer = FitScorer()

    first = scorer.score(requirements, matches)
    second = scorer.score(requirements, matches)
    contributions = first.calculation_details["component_contributions"]

    assert first == second
    assert isinstance(contributions, dict)
    assert round(sum(float(value) for value in contributions.values()), 2) == first.total_score


def test_full_and_partial_must_coverage() -> None:
    full = FitScorer().score([requirement("req")], [match("req")])
    partial = FitScorer().score(
        [requirement("req")], [match("req", VerificationStatus.PARTIALLY_VERIFIED)]
    )

    assert must_coverage(full) == 100.0
    assert must_coverage(partial) == 65.0


def test_no_must_requirements_have_full_coverage() -> None:
    score = FitScorer().score(
        [requirement("req", obligation=RequirementObligation.PREFERENCE)], [match("req")]
    )
    assert must_coverage(score) == 100.0


def test_unknown_match_requirement_is_rejected() -> None:
    with pytest.raises(FitScoringValidationError, match="Unknown requirement"):
        FitScorer().score([requirement("known")], [match("known"), match("unknown")])


def test_missing_match_is_rejected() -> None:
    with pytest.raises(FitScoringValidationError, match="Missing matches"):
        FitScorer().score([requirement("req")], [])


def test_duplicate_match_is_rejected() -> None:
    with pytest.raises(FitScoringValidationError, match="At most one match"):
        FitScorer().score([requirement("req")], [match("req"), match("req")])
