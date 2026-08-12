"""Aggregate state passed through the application workflow."""

from pydantic import BaseModel, Field

from application_agent.domain.models.job import JobRequirement
from application_agent.domain.models.matching import JobFitReport, RequirementMatch
from application_agent.domain.models.types import NonEmptyStr


class AgentState(BaseModel):
    job_id: NonEmptyStr
    phase: NonEmptyStr
    parsed_requirements: list[JobRequirement] = Field(default_factory=list)
    matches: list[RequirementMatch] = Field(default_factory=list)
    unresolved_items: list[NonEmptyStr] = Field(default_factory=list)
    tool_call_count: int = Field(default=0, ge=0)
    repeated_tool_calls: dict[NonEmptyStr, int] = Field(default_factory=dict)
    warnings: list[NonEmptyStr] = Field(default_factory=list)
    final_report: JobFitReport | None = None
