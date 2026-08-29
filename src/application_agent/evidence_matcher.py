"""Application service for LLM-assisted, deterministically validated evidence matching."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, RootModel, ValidationError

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
    EvidencePromptCandidate,
    build_evidence_matching_user_prompt,
)

POSITIVE_STATUSES = frozenset(
    {
        VerificationStatus.VERIFIED,
        VerificationStatus.PARTIALLY_VERIFIED,
        VerificationStatus.INFERRED,
    }
)
MAX_EVIDENCE_CANDIDATES = 5


class _MatchOutputBase(BaseModel):
    """Fields shared by all internal semantic match variants."""

    confidence: Confidence
    explanation: NonEmptyStr
    human_review_required: bool = False
    warnings: list[NonEmptyStr] = Field(default_factory=list)


class _VerifiedMatchOutput(_MatchOutputBase):
    status: Literal[VerificationStatus.VERIFIED]
    candidate_references: list[NonEmptyStr] = Field(min_length=1)
    transfer_reasoning: NonEmptyStr | None = None


class _PartiallyVerifiedMatchOutput(_MatchOutputBase):
    status: Literal[VerificationStatus.PARTIALLY_VERIFIED]
    candidate_references: list[NonEmptyStr] = Field(min_length=1)
    transfer_reasoning: NonEmptyStr | None = None


class _InferredMatchOutput(_MatchOutputBase):
    status: Literal[VerificationStatus.INFERRED]
    candidate_references: list[NonEmptyStr] = Field(min_length=1)
    transfer_reasoning: NonEmptyStr


class _UnsupportedMatchOutput(_MatchOutputBase):
    status: Literal[VerificationStatus.UNSUPPORTED]
    candidate_references: list[NonEmptyStr] = Field(default_factory=list)
    transfer_reasoning: NonEmptyStr | None = None


class _ConflictingMatchOutput(_MatchOutputBase):
    status: Literal[VerificationStatus.CONFLICTING]
    candidate_references: list[NonEmptyStr] = Field(default_factory=list)
    transfer_reasoning: NonEmptyStr | None = None


_MatchOutputVariant = Annotated[
    _VerifiedMatchOutput
    | _PartiallyVerifiedMatchOutput
    | _InferredMatchOutput
    | _UnsupportedMatchOutput
    | _ConflictingMatchOutput,
    Field(discriminator="status"),
]


class _EvidenceMatchOutput(RootModel[_MatchOutputVariant]):
    """Discriminated structured output schema sent to the LLM provider."""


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
        if len(candidates) > MAX_EVIDENCE_CANDIDATES:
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

        reference_to_evidence_id = {
            f"candidate_{index}": evidence_id
            for index, evidence_id in enumerate(candidate_ids, start=1)
        }
        prompt_candidates = [
            EvidencePromptCandidate(
                candidate_reference=candidate_reference,
                claim=evidence_by_id[evidence_id].claim,
                context=evidence_by_id[evidence_id].context,
                organization=evidence_by_id[evidence_id].organization,
                project=evidence_by_id[evidence_id].project,
                period=evidence_by_id[evidence_id].period,
                technologies=evidence_by_id[evidence_id].technologies,
                responsibilities=evidence_by_id[evidence_id].responsibilities,
                measurable_result=evidence_by_id[evidence_id].measurable_result,
                verification_status=evidence_by_id[evidence_id].verification_status,
            )
            for candidate_reference, evidence_id in reference_to_evidence_id.items()
        ]
        try:
            structured_output = self._llm_provider.generate_structured(
                system_prompt=EVIDENCE_MATCHING_SYSTEM_PROMPT,
                user_prompt=build_evidence_matching_user_prompt(requirement, prompt_candidates),
                output_schema=_EvidenceMatchOutput,
            )
        except InvalidStructuredOutputError as error:
            raise InvalidStructuredOutputError(
                f"stage=evidence_matcher requirement_id={requirement.requirement_id}: {error}"
            ) from error
        except ValidationError as error:
            raise InvalidStructuredOutputError(
                f"stage=evidence_matcher requirement_id={requirement.requirement_id}: "
                "The evidence matching output could not be validated"
            ) from error

        output = structured_output.root
        self._validate_output(
            output,
            requirement_id=requirement.requirement_id,
            allowed_references=set(reference_to_evidence_id),
        )
        evidence_ids = [
            reference_to_evidence_id[reference] for reference in output.candidate_references
        ]
        return RequirementMatch(
            requirement_id=requirement.requirement_id,
            evidence_ids=evidence_ids,
            **output.model_dump(exclude={"candidate_references"}),
        )

    @staticmethod
    def _validate_output(
        output: _MatchOutputVariant,
        *,
        requirement_id: str,
        allowed_references: set[str],
    ) -> None:
        references = output.candidate_references
        diagnostic_context = (
            f"requirement_id={requirement_id}, status={output.status.value}, "
            f"candidate_references={references}, "
            f"allowed_candidate_references={sorted(allowed_references)}"
        )
        if len(references) != len(set(references)):
            raise EvidenceMatchingValidationError(
                f"Candidate references must be unique ({diagnostic_context})"
            )
        unknown_references = sorted(set(references) - allowed_references)
        if unknown_references:
            raise EvidenceMatchingValidationError(
                "Match referenced unknown candidates: "
                + ", ".join(unknown_references)
                + f" ({diagnostic_context})"
            )
        if output.status in POSITIVE_STATUSES and not references:
            raise EvidenceMatchingValidationError(
                f"{output.status.value} requires at least one candidate reference "
                f"({diagnostic_context})"
            )
        if output.status is VerificationStatus.INFERRED and not output.transfer_reasoning:
            raise EvidenceMatchingValidationError(
                f"INFERRED requires transfer_reasoning ({diagnostic_context})"
            )
