"""Deterministic recommendation rules for scoring baseline V1."""

from application_agent.domain.enums import Recommendation
from application_agent.domain.models import (
    FitScore,
    HardBlocker,
    RecommendationDecision,
    RequirementMatch,
)
from application_agent.scoring import must_coverage

SKIP_SCORE_THRESHOLD = 50.0
APPLY_SCORE_THRESHOLD = 70.0
SKIP_MUST_COVERAGE_THRESHOLD = 50.0
APPLY_MUST_COVERAGE_THRESHOLD = 70.0


class RecommendationService:
    """Apply SKIP, then CONSIDER, then APPLY rules without an LLM."""

    def recommend(
        self,
        fit_score: FitScore,
        hard_blockers: list[HardBlocker],
        matches: list[RequirementMatch],
    ) -> RecommendationDecision:
        coverage = must_coverage(fit_score)
        confirmed = [item for item in hard_blockers if item.confirmed]
        unresolved = [item for item in hard_blockers if not item.confirmed]
        review_matches = [item for item in matches if item.human_review_required]

        skip_reasons: list[str] = []
        if confirmed:
            skip_reasons.append("At least one confirmed hard blocker exists")
        if fit_score.total_score < SKIP_SCORE_THRESHOLD:
            skip_reasons.append("Total score is below 50")
        if coverage < SKIP_MUST_COVERAGE_THRESHOLD:
            skip_reasons.append("MUST coverage is below 50")
        if skip_reasons:
            recommendation = Recommendation.SKIP
            reasons = skip_reasons
        else:
            consider_reasons: list[str] = []
            if fit_score.total_score < APPLY_SCORE_THRESHOLD:
                consider_reasons.append("Total score is below 70")
            if coverage < APPLY_MUST_COVERAGE_THRESHOLD:
                consider_reasons.append("MUST coverage is below 70")
            if unresolved:
                consider_reasons.append("At least one critical condition is unresolved")
            if review_matches:
                consider_reasons.append("At least one relevant match requires human review")
            if consider_reasons:
                recommendation = Recommendation.CONSIDER
                reasons = consider_reasons
            else:
                recommendation = Recommendation.APPLY
                reasons = ["Score, MUST coverage, and critical conditions satisfy APPLY rules"]

        return RecommendationDecision(
            recommendation=recommendation,
            total_score=fit_score.total_score,
            must_coverage=coverage,
            reasons=reasons,
        )
