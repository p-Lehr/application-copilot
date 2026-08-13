from copy import deepcopy
from typing import TypeVar

import pytest
from pydantic import BaseModel

from application_agent.adapters.llm.fake_provider import FakeLLMProvider
from application_agent.domain.enums import (
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import (
    CandidateProfile,
    EvidenceCandidate,
    ExperienceEvidence,
    JobRequirement,
    RolePreferences,
)
from application_agent.errors import EvidenceMatchingValidationError
from application_agent.evidence_matcher import EvidenceMatcher

OutputT = TypeVar("OutputT", bound=BaseModel)


def make_requirement() -> JobRequirement:
    return JobRequirement(
        requirement_id="req-python",
        description="Professional Python experience",
        normalized_name="python",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="Professional Python experience",
        mentioned_technologies=["Python"],
    )


def make_evidence(evidence_id: str = "ev-python") -> ExperienceEvidence:
    return ExperienceEvidence(
        evidence_id=evidence_id,
        claim="Developed Python services",
        context="Backend project",
        technologies=["Python"],
        responsibilities=["Service development"],
        source_reference="test fixture",
        verification_status=VerificationStatus.VERIFIED,
    )


def make_profile(*evidence: ExperienceEvidence) -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Software engineer",
        role_preferences=RolePreferences(),
        evidence_items=list(evidence),
    )


def make_candidate(evidence_id: str = "ev-python") -> EvidenceCandidate:
    return EvidenceCandidate(
        evidence_id=evidence_id,
        score=6,
        reasons=["exact technology overlap (+5): python"],
    )


def response(
    status: VerificationStatus,
    *,
    evidence_ids: list[str] | None = None,
    transfer_reasoning: str | None = None,
    human_review_required: bool = False,
) -> dict[str, object]:
    return {
        "status": status.value,
        "evidence_ids": evidence_ids or [],
        "confidence": 0.9,
        "explanation": "Evidence-based assessment.",
        "transfer_reasoning": transfer_reasoning,
        "human_review_required": human_review_required,
        "warnings": [],
    }


@pytest.mark.parametrize(
    ("status", "transfer_reasoning"),
    [
        (VerificationStatus.VERIFIED, None),
        (VerificationStatus.PARTIALLY_VERIFIED, None),
        (VerificationStatus.INFERRED, "Python experience transfers to this framework."),
    ],
)
def test_positive_matches_use_provided_evidence(
    status: VerificationStatus, transfer_reasoning: str | None
) -> None:
    evidence = make_evidence()
    matcher = EvidenceMatcher(
        FakeLLMProvider(
            response(
                status,
                evidence_ids=[evidence.evidence_id],
                transfer_reasoning=transfer_reasoning,
            )
        )
    )

    result = matcher.match(make_requirement(), [make_candidate()], make_profile(evidence))

    assert result.status is status
    assert result.evidence_ids == [evidence.evidence_id]
    assert result.transfer_reasoning == transfer_reasoning


def test_unsupported_match_may_have_no_evidence_ids() -> None:
    evidence = make_evidence()
    matcher = EvidenceMatcher(FakeLLMProvider(response(VerificationStatus.UNSUPPORTED)))

    result = matcher.match(make_requirement(), [make_candidate()], make_profile(evidence))

    assert result.status is VerificationStatus.UNSUPPORTED
    assert result.evidence_ids == []


class FailingProvider:
    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[OutputT],
    ) -> OutputT:
        raise AssertionError("Provider must not be called")


def test_empty_candidate_list_returns_unsupported_without_llm_call() -> None:
    result = EvidenceMatcher(FailingProvider()).match(
        make_requirement(), [], make_profile(make_evidence())
    )

    assert result.status is VerificationStatus.UNSUPPORTED
    assert result.evidence_ids == []
    assert result.confidence == 1.0


def test_invented_evidence_id_is_rejected() -> None:
    matcher = EvidenceMatcher(
        FakeLLMProvider(response(VerificationStatus.VERIFIED, evidence_ids=["invented-id"]))
    )

    with pytest.raises(EvidenceMatchingValidationError, match="outside the provided"):
        matcher.match(make_requirement(), [make_candidate()], make_profile(make_evidence()))


def test_positive_match_without_evidence_id_is_rejected() -> None:
    matcher = EvidenceMatcher(FakeLLMProvider(response(VerificationStatus.VERIFIED)))

    with pytest.raises(EvidenceMatchingValidationError, match="requires at least one"):
        matcher.match(make_requirement(), [make_candidate()], make_profile(make_evidence()))


def test_inferred_without_transfer_reasoning_is_rejected() -> None:
    matcher = EvidenceMatcher(
        FakeLLMProvider(response(VerificationStatus.INFERRED, evidence_ids=["ev-python"]))
    )

    with pytest.raises(EvidenceMatchingValidationError, match="requires transfer_reasoning"):
        matcher.match(make_requirement(), [make_candidate()], make_profile(make_evidence()))


def test_candidate_missing_from_profile_is_rejected_before_llm_call() -> None:
    with pytest.raises(EvidenceMatchingValidationError, match="do not exist"):
        EvidenceMatcher(FailingProvider()).match(
            make_requirement(), [make_candidate("ev-missing")], make_profile(make_evidence())
        )


def test_more_than_five_candidates_are_rejected() -> None:
    candidates = [make_candidate(f"ev-{index}") for index in range(6)]

    with pytest.raises(EvidenceMatchingValidationError, match="At most five"):
        EvidenceMatcher(FailingProvider()).match(make_requirement(), candidates, make_profile())


def test_matcher_does_not_mutate_inputs() -> None:
    requirement = make_requirement()
    evidence = make_evidence()
    candidates = [make_candidate()]
    profile = make_profile(evidence)
    originals = deepcopy((requirement, candidates, profile))
    matcher = EvidenceMatcher(
        FakeLLMProvider(response(VerificationStatus.VERIFIED, evidence_ids=[evidence.evidence_id]))
    )

    matcher.match(requirement, candidates, profile)

    assert (requirement, candidates, profile) == originals
