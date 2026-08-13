from application_agent.claim_validator import ClaimValidator
from application_agent.domain.enums import ClaimValidationResult, VerificationStatus
from application_agent.domain.models import (
    CandidateProfile,
    ExperienceEvidence,
    RequirementMatch,
    RolePreferences,
)


def make_profile() -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Test profile",
        role_preferences=RolePreferences(),
        evidence_items=[
            ExperienceEvidence(
                evidence_id="ev-1",
                claim="Developed Python services",
                context="Backend project",
                source_reference="test fixture",
                verification_status=VerificationStatus.VERIFIED,
            )
        ],
    )


def make_match(
    *,
    status: VerificationStatus = VerificationStatus.VERIFIED,
    evidence_ids: list[str] | None = None,
    transfer_reasoning: str | None = None,
    human_review_required: bool = False,
) -> RequirementMatch:
    return RequirementMatch(
        requirement_id="req-1",
        status=status,
        evidence_ids=["ev-1"] if evidence_ids is None else evidence_ids,
        confidence=0.9,
        explanation="Evidence-based assessment.",
        transfer_reasoning=transfer_reasoning,
        human_review_required=human_review_required,
    )


def test_claim_validator_approves_valid_positive_match() -> None:
    result = ClaimValidator().validate(make_match(), make_profile())

    assert result.result is ClaimValidationResult.APPROVED


def test_claim_validator_rejects_unknown_evidence() -> None:
    result = ClaimValidator().validate(make_match(evidence_ids=["invented-id"]), make_profile())

    assert result.result is ClaimValidationResult.REJECTED
    assert result.reasons == ["Unknown evidence IDs: invented-id"]


def test_claim_validator_rejects_positive_match_without_evidence() -> None:
    result = ClaimValidator().validate(make_match(evidence_ids=[]), make_profile())

    assert result.result is ClaimValidationResult.REJECTED


def test_claim_validator_rejects_inferred_without_transfer_reasoning() -> None:
    result = ClaimValidator().validate(
        make_match(status=VerificationStatus.INFERRED), make_profile()
    )

    assert result.result is ClaimValidationResult.REJECTED


def test_claim_validator_approves_inferred_with_transfer_reasoning() -> None:
    result = ClaimValidator().validate(
        make_match(
            status=VerificationStatus.INFERRED,
            transfer_reasoning="Documented Python experience is transferable.",
        ),
        make_profile(),
    )

    assert result.result is ClaimValidationResult.APPROVED


def test_claim_validator_requires_human_review_for_flagged_match() -> None:
    result = ClaimValidator().validate(make_match(human_review_required=True), make_profile())

    assert result.result is ClaimValidationResult.HUMAN_REVIEW_REQUIRED


def test_claim_validator_requires_human_review_for_conflicting_match() -> None:
    result = ClaimValidator().validate(
        make_match(status=VerificationStatus.CONFLICTING), make_profile()
    )

    assert result.result is ClaimValidationResult.HUMAN_REVIEW_REQUIRED
