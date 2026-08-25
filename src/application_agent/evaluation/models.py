"""Schema for independently labeled system-evaluation ground truth."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from application_agent.domain.enums import (
    MatchStatus,
    Recommendation,
    RequirementCategory,
    RequirementObligation,
)
from application_agent.domain.models.types import NonEmptyStr, YearsExperience


class EvaluationFitBucket(StrEnum):
    GOOD = "GOOD"
    MEDIUM = "MEDIUM"
    POOR = "POOR"
    EDGE_CASE = "EDGE_CASE"


class EvaluationLanguage(StrEnum):
    DE = "de"
    EN = "en"


class LabelDecision(StrEnum):
    SCORE = "SCORE"
    REVIEW_ONLY = "REVIEW_ONLY"
    EXCLUDE = "EXCLUDE"


class ExpectedRequirement(BaseModel):
    label_id: str = Field(pattern=r"^gt_req_\d{3}$")
    description: NonEmptyStr
    normalized_name: NonEmptyStr
    source_text: NonEmptyStr
    alignment_text: str | None = None
    category: RequirementCategory
    obligation: RequirementObligation
    required_years: YearsExperience | None = None
    mentioned_technologies: list[NonEmptyStr] = Field(default_factory=list)
    constraints: list[NonEmptyStr] = Field(default_factory=list)
    retrieval_relevant_evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    match_supporting_evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    expected_match_status: MatchStatus
    label_decision: LabelDecision
    label_notes: str | None = None

    @field_validator("alignment_text")
    @classmethod
    def alignment_text_is_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("alignment_text must not be empty when provided")
        return value

    @model_validator(mode="after")
    def evidence_ids_are_consistent(self) -> ExpectedRequirement:
        relevant = self.retrieval_relevant_evidence_ids
        supporting = self.match_supporting_evidence_ids
        if len(relevant) != len(set(relevant)):
            raise ValueError("retrieval_relevant_evidence_ids must not contain duplicates")
        if len(supporting) != len(set(supporting)):
            raise ValueError("match_supporting_evidence_ids must not contain duplicates")
        if not set(supporting).issubset(relevant):
            raise ValueError(
                "match_supporting_evidence_ids must be a subset of retrieval_relevant_evidence_ids"
            )
        if self.alignment_text is not None:
            normalized_alignment = " ".join(self.alignment_text.casefold().split())
            normalized_source = " ".join(self.source_text.casefold().split())
            if normalized_alignment not in normalized_source:
                raise ValueError(
                    "alignment_text must occur in source_text after whitespace normalization"
                )
        return self


class ExpectedHardBlocker(BaseModel):
    blocker_type: NonEmptyStr
    source_text: NonEmptyStr
    reason: NonEmptyStr
    confirmed: bool


class ExpectedUnresolvedCondition(BaseModel):
    condition_type: NonEmptyStr
    source_text: NonEmptyStr
    reason: NonEmptyStr


class SystemEvaluationGroundTruth(BaseModel):
    expected_requirements: list[ExpectedRequirement] = Field(default_factory=list)
    expected_recommendation: Recommendation
    expected_hard_blockers: list[ExpectedHardBlocker] = Field(default_factory=list)
    expected_unresolved_conditions: list[ExpectedUnresolvedCondition] = Field(default_factory=list)
    known_candidate_gaps: list[NonEmptyStr] = Field(default_factory=list)


class SystemEvaluationCase(BaseModel):
    schema_version: Literal["1.1"]
    case_id: str = Field(pattern=r"^eval_job_\d{3}$")
    fit_bucket: EvaluationFitBucket
    language: EvaluationLanguage
    expected_title: NonEmptyStr
    expected_company: str | None = None
    source_name: NonEmptyStr
    source_url: str | None = None
    raw_job_text: NonEmptyStr
    ground_truth: SystemEvaluationGroundTruth
    notes: str | None = None

    @model_validator(mode="after")
    def ground_truth_is_consistent_with_job_text(self) -> SystemEvaluationCase:
        requirements = self.ground_truth.expected_requirements
        label_ids = [requirement.label_id for requirement in requirements]
        if len(label_ids) != len(set(label_ids)):
            raise ValueError("label_ids must be unique within a system evaluation case")

        sources = [
            *(requirement.source_text for requirement in requirements),
            *(blocker.source_text for blocker in self.ground_truth.expected_hard_blockers),
            *(
                condition.source_text
                for condition in self.ground_truth.expected_unresolved_conditions
            ),
        ]
        missing = next((source for source in sources if source not in self.raw_job_text), None)
        if missing is not None:
            raise ValueError(f"source_text is not contained verbatim in raw_job_text: {missing!r}")
        return self
