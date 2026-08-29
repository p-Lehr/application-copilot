"""Tool adapter for the existing evidence matcher."""

from typing import Protocol

from pydantic import BaseModel, Field

from application_agent.domain.models import (
    CandidateProfile,
    EvidenceCandidate,
    JobRequirement,
    RequirementMatch,
)
from application_agent.evidence_matcher import MAX_EVIDENCE_CANDIDATES


class RequirementMatchingService(Protocol):
    """Narrow dependency required by the tool adapter."""

    def match(
        self,
        requirement: JobRequirement,
        candidates: list[EvidenceCandidate],
        profile: CandidateProfile,
    ) -> RequirementMatch: ...


class MatchRequirementInput(BaseModel):
    requirement: JobRequirement
    candidates: list[EvidenceCandidate] = Field(max_length=MAX_EVIDENCE_CANDIDATES)
    profile: CandidateProfile


class MatchRequirementOutput(BaseModel):
    requirement_match: RequirementMatch


class MatchRequirementTool:
    """Validate the tool boundary and delegate all matching to EvidenceMatcher."""

    name = "match_requirement"
    description = "Assess how strongly available evidence supports a job requirement."
    input_model = MatchRequirementInput
    output_model = MatchRequirementOutput

    def __init__(self, evidence_matcher: RequirementMatchingService) -> None:
        self._evidence_matcher = evidence_matcher

    def execute(self, tool_input: MatchRequirementInput) -> MatchRequirementOutput:
        requirement_match = self._evidence_matcher.match(
            tool_input.requirement,
            tool_input.candidates,
            tool_input.profile,
        )
        return self.output_model(requirement_match=requirement_match)
