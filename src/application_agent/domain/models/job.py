"""Job advertisement domain models."""

from pydantic import BaseModel, Field

from application_agent.domain.enums import RequirementCategory, RequirementObligation
from application_agent.domain.models.types import NonEmptyStr, Ratio, YearsExperience


class JobRequirement(BaseModel):
    requirement_id: NonEmptyStr
    description: NonEmptyStr
    normalized_name: NonEmptyStr
    category: RequirementCategory
    obligation: RequirementObligation
    importance: Ratio
    source_text: NonEmptyStr
    required_years: YearsExperience | None = None
    mentioned_technologies: list[NonEmptyStr] = Field(default_factory=list)
    constraints: list[NonEmptyStr] = Field(default_factory=list)
    ambiguity_notes: list[NonEmptyStr] = Field(default_factory=list)


class JobAdvertisement(BaseModel):
    job_id: NonEmptyStr
    title: NonEmptyStr
    company: NonEmptyStr
    raw_text: NonEmptyStr
    source: NonEmptyStr
    location: NonEmptyStr | None = None
    employment_type: NonEmptyStr | None = None
    parsed_requirements: list[JobRequirement] = Field(default_factory=list)
    metadata: dict[str, object] = Field(default_factory=dict)
