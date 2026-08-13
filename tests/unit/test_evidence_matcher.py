from copy import deepcopy
from typing import TypeVar

import pytest
from pydantic import BaseModel, ValidationError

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
from application_agent.errors import (
    EvidenceMatchingValidationError,
    InvalidStructuredOutputError,
)
from application_agent.evidence_matcher import EvidenceMatcher, _EvidenceMatchOutput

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
    candidate_references: list[str] | None = None,
    transfer_reasoning: str | None = None,
    human_review_required: bool = False,
) -> dict[str, object]:
    return {
        "status": status.value,
        "candidate_references": candidate_references or [],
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
                candidate_references=["candidate_1"],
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


class InvalidOutputProvider:
    def __init__(self) -> None:
        self.error = InvalidStructuredOutputError("provider structured output failed")

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[OutputT],
    ) -> OutputT:
        raise self.error


def test_empty_candidate_list_returns_unsupported_without_llm_call() -> None:
    result = EvidenceMatcher(FailingProvider()).match(
        make_requirement(), [], make_profile(make_evidence())
    )

    assert result.status is VerificationStatus.UNSUPPORTED
    assert result.evidence_ids == []
    assert result.confidence == 1.0


def test_matcher_adds_requirement_context_and_preserves_provider_error_chain() -> None:
    provider = InvalidOutputProvider()

    with pytest.raises(InvalidStructuredOutputError) as error_info:
        EvidenceMatcher(provider).match(
            make_requirement(), [make_candidate()], make_profile(make_evidence())
        )

    assert "stage=evidence_matcher requirement_id=req-python" in str(error_info.value)
    assert error_info.value.__cause__ is provider.error


def test_unknown_candidate_reference_is_rejected() -> None:
    matcher = EvidenceMatcher(
        FakeLLMProvider(
            response(VerificationStatus.VERIFIED, candidate_references=["candidate_99"])
        )
    )

    with pytest.raises(EvidenceMatchingValidationError) as captured:
        matcher.match(make_requirement(), [make_candidate()], make_profile(make_evidence()))

    message = str(captured.value)
    assert "unknown candidates: candidate_99" in message
    assert "requirement_id=req-python" in message
    assert "status=VERIFIED" in message
    assert "candidate_references=['candidate_99']" in message
    assert "allowed_candidate_references=['candidate_1']" in message


def test_positive_match_without_candidate_reference_is_invalid_structured_output() -> None:
    matcher = EvidenceMatcher(FakeLLMProvider(response(VerificationStatus.VERIFIED)))

    with pytest.raises(InvalidStructuredOutputError, match="could not be validated"):
        matcher.match(make_requirement(), [make_candidate()], make_profile(make_evidence()))


def test_inferred_without_transfer_reasoning_is_rejected() -> None:
    matcher = EvidenceMatcher(
        FakeLLMProvider(response(VerificationStatus.INFERRED, candidate_references=["candidate_1"]))
    )

    with pytest.raises(InvalidStructuredOutputError, match="could not be validated"):
        matcher.match(make_requirement(), [make_candidate()], make_profile(make_evidence()))


@pytest.mark.parametrize(
    "status",
    [
        VerificationStatus.VERIFIED,
        VerificationStatus.PARTIALLY_VERIFIED,
        VerificationStatus.INFERRED,
    ],
)
def test_internal_output_rejects_positive_status_without_candidate_reference(
    status: VerificationStatus,
) -> None:
    with pytest.raises(ValidationError, match="at least 1 item"):
        _EvidenceMatchOutput.model_validate(response(status))


def test_internal_output_rejects_inferred_without_transfer_reasoning() -> None:
    with pytest.raises(ValidationError, match="valid string"):
        _EvidenceMatchOutput.model_validate(
            response(VerificationStatus.INFERRED, candidate_references=["candidate_1"])
        )


def test_internal_output_accepts_unsupported_without_candidate_reference() -> None:
    output = _EvidenceMatchOutput.model_validate(response(VerificationStatus.UNSUPPORTED))

    assert output.root.candidate_references == []


def test_internal_output_keeps_conflicting_candidate_semantics() -> None:
    without_candidate = _EvidenceMatchOutput.model_validate(
        response(VerificationStatus.CONFLICTING)
    )
    with_candidate = _EvidenceMatchOutput.model_validate(
        response(VerificationStatus.CONFLICTING, candidate_references=["candidate_1"])
    )

    assert without_candidate.root.candidate_references == []
    assert with_candidate.root.candidate_references == ["candidate_1"]


@pytest.mark.parametrize(
    ("definition_name", "status"),
    [
        ("_VerifiedMatchOutput", VerificationStatus.VERIFIED),
        ("_PartiallyVerifiedMatchOutput", VerificationStatus.PARTIALLY_VERIFIED),
        ("_InferredMatchOutput", VerificationStatus.INFERRED),
    ],
)
def test_json_schema_requires_candidate_for_each_positive_variant(
    definition_name: str,
    status: VerificationStatus,
) -> None:
    schema = _EvidenceMatchOutput.model_json_schema()
    definition = schema["$defs"][definition_name]

    assert definition["properties"]["status"]["const"] == status.value
    assert definition["properties"]["candidate_references"]["minItems"] == 1


def test_json_schema_discriminates_status_variants_and_requires_inferred_reasoning() -> None:
    schema = _EvidenceMatchOutput.model_json_schema()
    discriminator = schema["discriminator"]
    inferred = schema["$defs"]["_InferredMatchOutput"]

    assert discriminator["propertyName"] == "status"
    assert set(discriminator["mapping"]) == {status.value for status in VerificationStatus}
    assert "transfer_reasoning" in inferred["required"]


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
        FakeLLMProvider(response(VerificationStatus.VERIFIED, candidate_references=["candidate_1"]))
    )

    matcher.match(requirement, candidates, profile)

    assert (requirement, candidates, profile) == originals


def test_multiple_candidate_references_map_to_real_evidence_ids() -> None:
    first = make_evidence("ev-first")
    second = make_evidence("ev-second")
    matcher = EvidenceMatcher(
        FakeLLMProvider(
            response(
                VerificationStatus.PARTIALLY_VERIFIED,
                candidate_references=["candidate_2", "candidate_1"],
            )
        )
    )

    result = matcher.match(
        make_requirement(),
        [make_candidate("ev-first"), make_candidate("ev-second")],
        make_profile(first, second),
    )

    assert result.evidence_ids == ["ev-second", "ev-first"]


def test_duplicate_candidate_references_are_rejected() -> None:
    matcher = EvidenceMatcher(
        FakeLLMProvider(
            response(
                VerificationStatus.VERIFIED,
                candidate_references=["candidate_1", "candidate_1"],
            )
        )
    )

    with pytest.raises(EvidenceMatchingValidationError, match="must be unique"):
        matcher.match(make_requirement(), [make_candidate()], make_profile(make_evidence()))


class PromptCapturingProvider:
    def __init__(self) -> None:
        self.user_prompt = ""

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[OutputT],
    ) -> OutputT:
        self.user_prompt = user_prompt
        return output_schema.model_validate(
            response(VerificationStatus.VERIFIED, candidate_references=["candidate_1"])
        )


def test_prompt_uses_local_reference_and_hides_real_evidence_id() -> None:
    provider = PromptCapturingProvider()
    evidence = make_evidence("real-secret-evidence-id")

    result = EvidenceMatcher(provider).match(
        make_requirement(), [make_candidate(evidence.evidence_id)], make_profile(evidence)
    )

    assert '"candidate_reference": "candidate_1"' in provider.user_prompt
    assert "real-secret-evidence-id" not in provider.user_prompt
    assert result.evidence_ids == ["real-secret-evidence-id"]
