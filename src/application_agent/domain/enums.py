from enum import StrEnum


class VerificationStatus(StrEnum):
    VERIFIED = "VERIFIED"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    INFERRED = "INFERRED"
    UNSUPPORTED = "UNSUPPORTED"
    CONFLICTING = "CONFLICTING"


# Matching currently uses the verification vocabulary throughout the domain.  Keep the
# evaluation-facing name as an alias so both contexts share one enum rather than drifting.
MatchStatus = VerificationStatus


class RequirementCategory(StrEnum):
    TECHNOLOGY = "TECHNOLOGY"
    DOMAIN_KNOWLEDGE = "DOMAIN_KNOWLEDGE"
    RESPONSIBILITY = "RESPONSIBILITY"
    SOFT_SKILL = "SOFT_SKILL"
    EDUCATION = "EDUCATION"
    EXPERIENCE = "EXPERIENCE"
    LANGUAGE = "LANGUAGE"
    LOCATION = "LOCATION"
    TRAVEL = "TRAVEL"
    SENIORITY = "SENIORITY"
    EMPLOYMENT_CONDITION = "EMPLOYMENT_CONDITION"


class RequirementObligation(StrEnum):
    MUST = "MUST"
    STRONG_PREFERENCE = "STRONG_PREFERENCE"
    PREFERENCE = "PREFERENCE"
    RESPONSIBILITY = "RESPONSIBILITY"
    INFORMATIONAL = "INFORMATIONAL"


class ClaimValidationResult(StrEnum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    HUMAN_REVIEW_REQUIRED = "HUMAN_REVIEW_REQUIRED"


class Recommendation(StrEnum):
    APPLY = "APPLY"
    CONSIDER = "CONSIDER"
    SKIP = "SKIP"
