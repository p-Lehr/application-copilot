import pytest
from tests.unit.test_scoring import match, requirement

from application_agent.domain.enums import Recommendation, VerificationStatus
from application_agent.domain.models import FitScore, HardBlocker
from application_agent.recommendation_service import RecommendationService
from application_agent.scoring import FitScorer


def score(status: VerificationStatus = VerificationStatus.VERIFIED) -> FitScore:
    return FitScorer().score([requirement("req")], [match("req", status)])


def blocker(*, confirmed: bool) -> HardBlocker:
    return HardBlocker(
        blocker_type="LOCATION",
        reason="Structured conflict" if confirmed else "Condition unresolved",
        requirement_id="req",
        confirmed=confirmed,
    )


def test_apply_for_high_score_and_full_must_coverage() -> None:
    decision = RecommendationService().recommend(score(), [], [match("req")])
    assert decision.recommendation is Recommendation.APPLY


def test_consider_for_score_below_apply_threshold() -> None:
    decision = RecommendationService().recommend(
        score(VerificationStatus.PARTIALLY_VERIFIED),
        [],
        [match("req", VerificationStatus.PARTIALLY_VERIFIED)],
    )
    assert decision.recommendation is Recommendation.CONSIDER


def test_consider_for_must_coverage_below_apply_threshold() -> None:
    decision = RecommendationService().recommend(
        score(VerificationStatus.PARTIALLY_VERIFIED),
        [],
        [match("req", VerificationStatus.PARTIALLY_VERIFIED)],
    )
    assert "MUST coverage is below 70" in decision.reasons


@pytest.mark.parametrize("cause", ["unresolved", "review"])
def test_consider_for_unresolved_condition_or_human_review(cause: str) -> None:
    blockers = [blocker(confirmed=False)] if cause == "unresolved" else []
    req_match = match("req")
    if cause == "review":
        req_match = req_match.model_copy(update={"human_review_required": True})

    decision = RecommendationService().recommend(score(), blockers, [req_match])

    assert decision.recommendation is Recommendation.CONSIDER


def test_skip_for_low_score_and_low_must_coverage() -> None:
    decision = RecommendationService().recommend(
        score(VerificationStatus.INFERRED),
        [],
        [match("req", VerificationStatus.INFERRED)],
    )
    assert decision.recommendation is Recommendation.SKIP
    assert "Total score is below 50" in decision.reasons
    assert "MUST coverage is below 50" in decision.reasons


def test_confirmed_hard_blocker_forces_skip_even_with_high_score() -> None:
    decision = RecommendationService().recommend(score(), [blocker(confirmed=True)], [match("req")])

    assert decision.total_score == 100.0
    assert decision.recommendation is Recommendation.SKIP
    assert decision.reasons == ["At least one confirmed hard blocker exists"]
