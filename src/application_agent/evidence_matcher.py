"""Application service for LLM-assisted, deterministically validated evidence matching."""

from pydantic import BaseModel, Field, ValidationError

from application_agent.domain.enums import VerificationStatus
from application_agent.domain.models import (
    CandidateProfile,
    EvidenceCandidate,
    JobRequirement,
    RequirementMatch,
)
from application_agent.domain.models.types import Confidence, NonEmptyStr
from application_agent.errors import EvidenceMatchingValidationError, InvalidStructuredOutputError
from application_agent.ports import LLMProvider
from application_agent.prompts.evidence_matching import (
    EVIDENCE_MATCHING_SYSTEM_PROMPT,
    build_evidence_matching_user_prompt,
)

POSITIVE_STATUSES = frozenset(
    {
        VerificationStatus.VERIFIED,
        VerificationStatus.PARTIALLY_VERIFIED,
        VerificationStatus.INFERRED,
    }
)


class _EvidenceMatchOutput(BaseModel):
    """Internal structured output expected from the LLM provider."""

    status: VerificationStatus
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    confidence: Confidence
    explanation: NonEmptyStr
    transfer_reasoning: NonEmptyStr | None = None
    human_review_required: bool = False
    warnings: list[NonEmptyStr] = Field(default_factory=list)


class EvidenceMatcher:
    """Semantically assess retrieved evidence and enforce deterministic boundaries."""

    def __init__(self, llm_provider: LLMProvider) -> None:
        self._llm_provider = llm_provider

    def match(
        self,
        requirement: JobRequirement,
        candidates: list[EvidenceCandidate],
        profile: CandidateProfile,
    ) -> RequirementMatch:
        if len(candidates) > 5:
            raise EvidenceMatchingValidationError("At most five evidence candidates are allowed")
        if not candidates:
            return RequirementMatch(
                requirement_id=requirement.requirement_id,
                status=VerificationStatus.UNSUPPORTED,
                confidence=1.0,
                explanation="No evidence candidates were provided.",
            )

        candidate_ids = [candidate.evidence_id for candidate in candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise EvidenceMatchingValidationError("Evidence candidate IDs must be unique")

        evidence_by_id = {item.evidence_id: item for item in profile.evidence_items}
        unknown_candidates = sorted(set(candidate_ids) - evidence_by_id.keys())
        if unknown_candidates:
            raise EvidenceMatchingValidationError(
                "Evidence candidates do not exist in CandidateProfile: "
                + ", ".join(unknown_candidates)
            )

        evidence_items = [evidence_by_id[evidence_id] for evidence_id in candidate_ids]
        try:
            output = self._llm_provider.generate_structured(
                system_prompt=EVIDENCE_MATCHING_SYSTEM_PROMPT,
                user_prompt=build_evidence_matching_user_prompt(requirement, evidence_items),
                output_schema=_EvidenceMatchOutput,
            )
        except ValidationError as error:
            raise InvalidStructuredOutputError(
                "The evidence matching output could not be validated"
            ) from error

        self._validate_output(output, allowed_ids=set(candidate_ids))
        return RequirementMatch(
            requirement_id=requirement.requirement_id,
            **output.model_dump(),
        )

    @staticmethod
    def _validate_output(output: _EvidenceMatchOutput, *, allowed_ids: set[str]) -> None:
        referenced_ids = set(output.evidence_ids)
        invented_ids = sorted(referenced_ids - allowed_ids)
        if invented_ids:
            raise EvidenceMatchingValidationError(
                "Match referenced evidence outside the provided candidates: "
                + ", ".join(invented_ids)
            )
        if output.status in POSITIVE_STATUSES and not referenced_ids:
            raise EvidenceMatchingValidationError(
                f"{output.status.value} requires at least one evidence ID"
            )
        if output.status is VerificationStatus.INFERRED and not output.transfer_reasoning:
            raise EvidenceMatchingValidationError("INFERRED requires transfer_reasoning")
