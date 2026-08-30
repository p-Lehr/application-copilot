"""Aggregate state and payload-free execution history for an agent workflow."""

from collections import Counter

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from application_agent.domain.enums import (
    AgentPhase,
    RequirementProgressStatus,
    ToolCallOutcome,
)
from application_agent.domain.models.job import JobRequirement
from application_agent.domain.models.matching import JobFitReport, RequirementMatch
from application_agent.domain.models.types import NonEmptyStr


class RequirementProgress(BaseModel):
    model_config = ConfigDict(frozen=True)

    requirement_id: NonEmptyStr
    status: RequirementProgressStatus = RequirementProgressStatus.PENDING


class ToolCallRecord(BaseModel):
    """Non-sensitive identity and outcome of an attempted tool call."""

    model_config = ConfigDict(frozen=True)

    tool_name: NonEmptyStr
    target_requirement_id: NonEmptyStr | None = None
    argument_fingerprint: NonEmptyStr
    outcome: ToolCallOutcome

    @property
    def semantic_operation(self) -> str:
        target = self.target_requirement_id or "<global>"
        return f"{self.tool_name}:{target}"


class AgentState(BaseModel):
    model_config = ConfigDict(frozen=True)

    job_id: NonEmptyStr
    phase: AgentPhase = AgentPhase.INITIALIZED
    parsed_requirements: list[JobRequirement] = Field(default_factory=list)
    requirement_progress: list[RequirementProgress] = Field(default_factory=list)
    matches: list[RequirementMatch] = Field(default_factory=list)
    unresolved_items: list[NonEmptyStr] = Field(default_factory=list)
    tool_call_history: tuple[ToolCallRecord, ...] = Field(default_factory=tuple)
    warnings: list[NonEmptyStr] = Field(default_factory=list)
    final_report: JobFitReport | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def tool_call_count(self) -> int:
        return len(self.tool_call_history)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def repeated_tool_calls(self) -> dict[str, int]:
        attempts = Counter(item.semantic_operation for item in self.tool_call_history)
        return {operation: count - 1 for operation, count in attempts.items() if count > 1}

    @model_validator(mode="after")
    def validate_requirement_progress_references(self) -> "AgentState":
        requirement_ids = [item.requirement_id for item in self.parsed_requirements]
        progress_ids = [item.requirement_id for item in self.requirement_progress]
        if len(requirement_ids) != len(set(requirement_ids)):
            raise ValueError("Parsed requirements contain duplicate references")
        if len(progress_ids) != len(set(progress_ids)):
            raise ValueError("Requirement progress contains duplicate references")
        if set(progress_ids) != set(requirement_ids):
            raise ValueError("Requirement progress references do not match parsed requirements")
        return self
