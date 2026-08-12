import pytest

from application_agent.domain.enums import (
    Recommendation,
    RequirementCategory,
    RequirementObligation,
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


def test_all_required_domain_enum_values_are_available() -> None:
    assert {status.value for status in VerificationStatus} == {
        "VERIFIED",
        "PARTIALLY_VERIFIED",
        "INFERRED",
        "UNSUPPORTED",
        "CONFLICTING",
    }
    assert {category.value for category in RequirementCategory} == {
        "TECHNOLOGY",
        "DOMAIN_KNOWLEDGE",
        "RESPONSIBILITY",
        "SOFT_SKILL",
        "EDUCATION",
        "EXPERIENCE",
        "LANGUAGE",
        "LOCATION",
        "TRAVEL",
        "SENIORITY",
        "EMPLOYMENT_CONDITION",
    }
    assert {obligation.value for obligation in RequirementObligation} == {
        "MUST",
        "STRONG_PREFERENCE",
        "PREFERENCE",
        "RESPONSIBILITY",
        "INFORMATIONAL",
    }
