"""Job-fit result domain models without matching or scoring behavior."""

from pydantic import BaseModel, Field

from application_agent.domain.enums import (
    ClaimValidationResult,
    Recommendation,
    VerificationStatus,
)
from application_agent.domain.models.job import JobAdvertisement
from application_agent.domain.models.types import Confidence, NonEmptyStr, Score


class RequirementMatch(BaseModel):
    requirement_id: NonEmptyStr
    status: VerificationStatus
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    confidence: Confidence
    explanation: NonEmptyStr
    transfer_reasoning: NonEmptyStr | None = None
    human_review_required: bool = False
    warnings: list[NonEmptyStr] = Field(default_factory=list)


class ClaimValidation(BaseModel):
    """Deterministic decision about whether a match may support a claim."""

    requirement_id: NonEmptyStr
    result: ClaimValidationResult
    reasons: list[NonEmptyStr] = Field(default_factory=list)


class HardBlocker(BaseModel):
    """A deterministic confirmed conflict or unresolved critical condition."""

    blocker_type: NonEmptyStr
    reason: NonEmptyStr
    requirement_id: NonEmptyStr | None = None
    source_reference: NonEmptyStr | None = None
    confirmed: bool


class RecommendationDecision(BaseModel):
    """Deterministic recommendation plus its reconstructable inputs."""

    recommendation: Recommendation
    total_score: Score
    must_coverage: Score
    reasons: list[NonEmptyStr] = Field(default_factory=list)


class FitScore(BaseModel):
    total_score: Score
    technical_score: Score
    experience_score: Score
    responsibility_score: Score
    preference_score: Score
    constraint_score: Score
    hard_blockers: list[HardBlocker] = Field(default_factory=list)
    calculation_details: dict[str, object] = Field(default_factory=dict)


class JobFitReport(BaseModel):
    job: JobAdvertisement
    matches: list[RequirementMatch] = Field(default_factory=list)
    fit_score: FitScore
    strengths: list[NonEmptyStr] = Field(default_factory=list)
    gaps: list[NonEmptyStr] = Field(default_factory=list)
    risks: list[NonEmptyStr] = Field(default_factory=list)
    unsupported_claims: list[NonEmptyStr] = Field(default_factory=list)
    recommendation: Recommendation
    positioning_strategy: NonEmptyStr
    interview_topics: list[NonEmptyStr] = Field(default_factory=list)
    metadata: dict[str, object] = Field(default_factory=dict)
