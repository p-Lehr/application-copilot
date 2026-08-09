import pytest

from application_agent.domain.enums import (
    Recommendation,
    RequirementCategory,
    VerificationStatus,
)


def test_verification_status_can_be_created_from_valid_string() -> None:
    status = VerificationStatus("VERIFIED")

    assert status is VerificationStatus.VERIFIED


def test_unknown_verification_status_is_rejected() -> None:
    with pytest.raises(ValueError):
        VerificationStatus("VERIFED")


def test_requirement_category_is_string_compatible() -> None:
    category = RequirementCategory.TECHNOLOGY

    assert category == "TECHNOLOGY"


def test_recommendation_values() -> None:
    assert Recommendation.APPLY.value == "APPLY"
    assert Recommendation.CONSIDER.value == "CONSIDER"
    assert Recommendation.SKIP.value == "SKIP"
