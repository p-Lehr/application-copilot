"""Domain types for the application agent."""

from application_agent.domain.enums import (
    MatchStatus,
    Recommendation,
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import (
    AgentState,
    CandidateProfile,
    ExperienceEvidence,
    FitScore,
    JobAdvertisement,
    JobFitReport,
    JobRequirement,
    RequirementMatch,
    RolePreferences,
    Skill,
)

__all__ = [
    "AgentState",
    "CandidateProfile",
    "ExperienceEvidence",
    "FitScore",
    "JobAdvertisement",
    "JobFitReport",
    "JobRequirement",
    "MatchStatus",
    "Recommendation",
    "RequirementCategory",
    "RequirementMatch",
    "RequirementObligation",
    "RolePreferences",
    "Skill",
    "VerificationStatus",
]
