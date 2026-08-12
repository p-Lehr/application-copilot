"""Candidate profile domain models."""

from datetime import date

from pydantic import BaseModel, Field

from application_agent.domain.enums import VerificationStatus
from application_agent.domain.models.types import NonEmptyStr, Ratio


class RolePreferences(BaseModel):
    preferred_roles: list[NonEmptyStr] = Field(default_factory=list)
    unwanted_roles: list[NonEmptyStr] = Field(default_factory=list)
    preferred_technical_share: Ratio | None = None
    preferred_organizational_share: Ratio | None = None
    remote_preference: NonEmptyStr | None = None
    maximum_travel: Ratio | None = None
    preferred_industries: list[NonEmptyStr] = Field(default_factory=list)
    excluded_industries: list[NonEmptyStr] = Field(default_factory=list)
    location_constraints: list[NonEmptyStr] = Field(default_factory=list)
    salary_expectation_optional: float | None = Field(default=None, ge=0)


class Skill(BaseModel):
    skill_id: NonEmptyStr
    name: NonEmptyStr
    normalized_name: NonEmptyStr
    category: NonEmptyStr
    proficiency: NonEmptyStr
    years_of_experience: float | None = Field(default=None, ge=0)
    last_used: date | None = None
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)


class ExperienceEvidence(BaseModel):
    evidence_id: NonEmptyStr
    claim: NonEmptyStr
    context: NonEmptyStr
    organization: NonEmptyStr | None = None
    project: NonEmptyStr | None = None
    period: NonEmptyStr | None = None
    technologies: list[NonEmptyStr] = Field(default_factory=list)
    responsibilities: list[NonEmptyStr] = Field(default_factory=list)
    measurable_result: NonEmptyStr | None = None
    source_reference: NonEmptyStr
    verification_status: VerificationStatus


class CandidateProfile(BaseModel):
    profile_id: NonEmptyStr
    summary: NonEmptyStr
    role_preferences: RolePreferences
    skills: list[Skill] = Field(default_factory=list)
    work_experiences: list[dict[str, object]] = Field(default_factory=list)
    projects: list[dict[str, object]] = Field(default_factory=list)
    education: list[dict[str, object]] = Field(default_factory=list)
    certifications: list[dict[str, object]] = Field(default_factory=list)
    constraints: dict[str, object] = Field(default_factory=dict)
    evidence_items: list[ExperienceEvidence] = Field(default_factory=list)
