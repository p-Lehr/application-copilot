"""Conservative deterministic hard-blocker evaluation."""

from application_agent.domain.enums import RequirementCategory, VerificationStatus
from application_agent.domain.models import (
    CandidateProfile,
    HardBlocker,
    JobRequirement,
    RequirementMatch,
)
from application_agent.errors import FitScoringValidationError

BLOCKER_TYPES: dict[RequirementCategory, str] = {
    RequirementCategory.LANGUAGE: "LANGUAGE",
    RequirementCategory.LOCATION: "LOCATION",
    RequirementCategory.TRAVEL: "TRAVEL",
    RequirementCategory.EMPLOYMENT_CONDITION: "EMPLOYMENT_CONDITION",
}


class HardBlockerEvaluator:
    """Report unresolved conditions; current models cannot prove structured conflicts."""

    def evaluate(
        self,
        requirements: list[JobRequirement],
        matches: list[RequirementMatch],
        profile: CandidateProfile,
    ) -> list[HardBlocker]:
        del profile  # Ground truth currently lacks comparable structured job-condition fields.
        matches_by_id = {match.requirement_id: match for match in matches}
        if len(matches_by_id) != len(matches):
            raise FitScoringValidationError("At most one match per requirement is allowed")
        blockers: list[HardBlocker] = []
        for requirement in requirements:
            blocker_type = BLOCKER_TYPES.get(requirement.category)
            if blocker_type is None:
                continue
            match = matches_by_id.get(requirement.requirement_id)
            if match is None:
                raise FitScoringValidationError(
                    f"Missing match for requirement: {requirement.requirement_id}"
                )
            if match.status in {
                VerificationStatus.UNSUPPORTED,
                VerificationStatus.CONFLICTING,
            }:
                blockers.append(
                    HardBlocker(
                        blocker_type=blocker_type,
                        reason=(
                            "The current domain model has no structured candidate/job values "
                            "that can deterministically confirm or dismiss this condition."
                        ),
                        requirement_id=requirement.requirement_id,
                        source_reference=requirement.source_text,
                        confirmed=False,
                    )
                )
        return blockers
