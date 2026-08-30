"""Shared deterministic construction of the final job-fit report."""

from application_agent.domain.models import (
    CandidateProfile,
    ClaimValidation,
    FitScore,
    JobAdvertisement,
    JobFitReport,
    RequirementMatch,
)
from application_agent.hard_blockers import HardBlockerEvaluator
from application_agent.recommendation_service import RecommendationService

POSITIONING_STRATEGY_PENDING = (
    "Positionierungsstrategie noch nicht erzeugt; sie ist nicht Bestandteil des Core-Workflows."
)


class AnalysisFinalizer:
    """Apply existing hard-blocker and recommendation services exactly once."""

    def __init__(
        self,
        hard_blocker_evaluator: HardBlockerEvaluator,
        recommendation_service: RecommendationService,
    ) -> None:
        self._hard_blocker_evaluator = hard_blocker_evaluator
        self._recommendation_service = recommendation_service

    def finalize(
        self,
        *,
        job: JobAdvertisement,
        profile: CandidateProfile,
        matches: list[RequirementMatch],
        claim_validations: list[ClaimValidation],
        fit_score: FitScore,
    ) -> JobFitReport:
        hard_blockers = self._hard_blocker_evaluator.evaluate(
            job.parsed_requirements, matches, profile
        )
        confirmed_blockers = [blocker for blocker in hard_blockers if blocker.confirmed]
        unresolved_blockers = [blocker for blocker in hard_blockers if not blocker.confirmed]
        fit_score = fit_score.model_copy(update={"hard_blockers": confirmed_blockers})
        decision = self._recommendation_service.recommend(fit_score, hard_blockers, matches)
        human_review_ids = [
            match.requirement_id for match in matches if match.human_review_required
        ]
        return JobFitReport(
            job=job,
            matches=matches,
            fit_score=fit_score,
            strengths=[],
            gaps=[],
            risks=[blocker.reason for blocker in hard_blockers],
            unsupported_claims=[],
            recommendation=decision.recommendation,
            positioning_strategy=POSITIONING_STRATEGY_PENDING,
            interview_topics=[],
            metadata={
                "claim_validations": [
                    validation.model_dump(mode="json") for validation in claim_validations
                ],
                "hard_blockers": [blocker.model_dump(mode="json") for blocker in hard_blockers],
                "confirmed_hard_blockers": [
                    blocker.model_dump(mode="json") for blocker in confirmed_blockers
                ],
                "unresolved_hard_blockers": [
                    blocker.model_dump(mode="json") for blocker in unresolved_blockers
                ],
                "recommendation_reasons": list(decision.reasons),
                "must_coverage": decision.must_coverage,
                "human_review_required": bool(human_review_ids),
                "human_review_requirement_ids": human_review_ids,
                "report_generation_pending": True,
            },
        )
