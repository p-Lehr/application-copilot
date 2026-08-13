"""Deterministic validation of requirement matches against profile ground truth."""

from application_agent.domain.enums import ClaimValidationResult, VerificationStatus
from application_agent.domain.models import CandidateProfile, ClaimValidation, RequirementMatch

POSITIVE_STATUSES = frozenset(
    {
        VerificationStatus.VERIFIED,
        VerificationStatus.PARTIALLY_VERIFIED,
        VerificationStatus.INFERRED,
    }
)


class ClaimValidator:
    """Decide whether a match may be used as support for a candidate claim."""

    def validate(self, match: RequirementMatch, profile: CandidateProfile) -> ClaimValidation:
        profile_ids = {item.evidence_id for item in profile.evidence_items}
        referenced_ids = set(match.evidence_ids)
        unknown_ids = sorted(referenced_ids - profile_ids)
        if unknown_ids:
            return self._rejected(match, "Unknown evidence IDs: " + ", ".join(unknown_ids))
        if match.status in POSITIVE_STATUSES and not referenced_ids:
            return self._rejected(match, f"{match.status.value} requires evidence")
        if match.status is VerificationStatus.INFERRED and not match.transfer_reasoning:
            return self._rejected(match, "INFERRED requires explicit transfer reasoning")
        if match.status is VerificationStatus.CONFLICTING or match.human_review_required:
            return ClaimValidation(
                requirement_id=match.requirement_id,
                result=ClaimValidationResult.HUMAN_REVIEW_REQUIRED,
                reasons=["Conflicting or explicitly uncertain evidence requires human review"],
            )
        return ClaimValidation(
            requirement_id=match.requirement_id,
            result=ClaimValidationResult.APPROVED,
            reasons=["Status and evidence references satisfy deterministic claim rules"],
        )

    @staticmethod
    def _rejected(match: RequirementMatch, reason: str) -> ClaimValidation:
        return ClaimValidation(
            requirement_id=match.requirement_id,
            result=ClaimValidationResult.REJECTED,
            reasons=[reason],
        )
