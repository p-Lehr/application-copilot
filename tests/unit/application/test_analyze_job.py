from copy import deepcopy
from typing import Any, cast

import pytest
import structlog
from prometheus_client import REGISTRY

from application_agent.application import AnalyzeJobUseCase
from application_agent.application.analysis_finalizer import POSITIONING_STRATEGY_PENDING
from application_agent.domain.enums import (
    ClaimValidationResult,
    Recommendation,
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import (
    CandidateProfile,
    ClaimValidation,
    EvidenceCandidate,
    FitScore,
    HardBlocker,
    JobAdvertisement,
    JobRequirement,
    RecommendationDecision,
    RequirementMatch,
    RolePreferences,
)
from application_agent.errors import (
    EvidenceMatchingValidationError,
    FitScoringValidationError,
    NoRequirementsExtractedError,
    RejectedClaimError,
)
from application_agent.observability import (
    bind_context,
    clear_context,
    record_embedding_call,
    record_model_call,
    record_retry,
)


def requirement(requirement_id: str) -> JobRequirement:
    return JobRequirement(
        requirement_id=requirement_id,
        description="Python experience",
        normalized_name="python",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="Python experience",
    )


def job(*requirements: JobRequirement) -> JobAdvertisement:
    return JobAdvertisement(
        job_id="job-1",
        title="Engineer",
        company="Example",
        raw_text="Job text",
        source="test",
        parsed_requirements=list(requirements),
    )


def profile() -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Engineer",
        role_preferences=RolePreferences(),
    )


def match(requirement_id: str) -> RequirementMatch:
    return RequirementMatch(
        requirement_id=requirement_id,
        status=VerificationStatus.UNSUPPORTED,
        confidence=1.0,
        explanation="No evidence",
    )


def fit_score() -> FitScore:
    return FitScore(
        total_score=80,
        technical_score=80,
        experience_score=0,
        responsibility_score=0,
        preference_score=0,
        constraint_score=0,
        calculation_details={"must_coverage": 80.0},
    )


class ParserStub:
    def __init__(self, result: JobAdvertisement, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[str, str, str]] = []

    def parse(self, job_text: str, *, job_id: str, source: str) -> JobAdvertisement:
        self.calls.append((job_text, job_id, source))
        if self.error:
            raise self.error
        return self.result


class RetrievalSpy:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def retrieve(
        self, requirement: JobRequirement, profile: CandidateProfile, top_k: int = 5
    ) -> list[EvidenceCandidate]:
        self.calls.append((requirement.requirement_id, top_k))
        return []


class MatcherStub:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.results: list[RequirementMatch] = []

    def match(
        self,
        requirement: JobRequirement,
        candidates: list[EvidenceCandidate],
        profile: CandidateProfile,
    ) -> RequirementMatch:
        if self.error:
            raise self.error
        result = match(requirement.requirement_id)
        self.results.append(result)
        return result


class ValidatorStub:
    def __init__(self, result: ClaimValidationResult = ClaimValidationResult.APPROVED) -> None:
        self.result = result

    def validate(self, match: RequirementMatch, profile: CandidateProfile) -> ClaimValidation:
        return ClaimValidation(
            requirement_id=match.requirement_id,
            result=self.result,
            reasons=["test validation reason"],
        )


class ScorerSpy:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.received: list[RequirementMatch] | None = None

    def score(
        self, requirements: list[JobRequirement], matches: list[RequirementMatch]
    ) -> FitScore:
        self.received = list(matches)
        if self.error:
            raise self.error
        return fit_score()


class BlockerStub:
    def __init__(self, blockers: list[HardBlocker] | None = None) -> None:
        self.blockers = blockers or []
        self.received: list[RequirementMatch] | None = None

    def evaluate(
        self,
        requirements: list[JobRequirement],
        matches: list[RequirementMatch],
        profile: CandidateProfile,
    ) -> list[HardBlocker]:
        self.received = list(matches)
        return self.blockers


class RecommendationSpy:
    def __init__(self) -> None:
        self.blockers: list[HardBlocker] | None = None
        self.matches: list[RequirementMatch] | None = None

    def recommend(
        self,
        fit_score: FitScore,
        hard_blockers: list[HardBlocker],
        matches: list[RequirementMatch],
    ) -> RecommendationDecision:
        self.blockers = list(hard_blockers)
        self.matches = list(matches)
        recommendation = (
            Recommendation.CONSIDER
            if any(match.human_review_required for match in matches)
            or any(not blocker.confirmed for blocker in hard_blockers)
            else Recommendation.APPLY
        )
        return RecommendationDecision(
            recommendation=recommendation,
            total_score=fit_score.total_score,
            must_coverage=80,
            reasons=["deterministic recommendation reason"],
        )


def use_case(
    parser: ParserStub,
    *,
    retrieval: RetrievalSpy | None = None,
    matcher: MatcherStub | None = None,
    validator: ValidatorStub | None = None,
    scorer: ScorerSpy | None = None,
    blockers: BlockerStub | None = None,
    recommendation: RecommendationSpy | None = None,
) -> tuple[AnalyzeJobUseCase, RetrievalSpy, MatcherStub, ScorerSpy, BlockerStub, RecommendationSpy]:
    retrieval = retrieval or RetrievalSpy()
    matcher = matcher or MatcherStub()
    scorer = scorer or ScorerSpy()
    blockers = blockers or BlockerStub()
    recommendation = recommendation or RecommendationSpy()
    case = AnalyzeJobUseCase(
        requirement_parser=cast(Any, parser),
        retrieval_provider=retrieval,
        evidence_matcher=cast(Any, matcher),
        claim_validator=cast(Any, validator or ValidatorStub()),
        fit_scorer=cast(Any, scorer),
        hard_blocker_evaluator=cast(Any, blockers),
        recommendation_service=cast(Any, recommendation),
    )
    return case, retrieval, matcher, scorer, blockers, recommendation


def test_happy_path_traverses_all_requirements_and_builds_report() -> None:
    parser = ParserStub(job(requirement("req-1"), requirement("req-2")))
    case, retrieval, _, scorer, _, recommendation = use_case(parser)
    candidate_profile = profile()
    original_profile = deepcopy(candidate_profile)

    report = case.analyze(
        job_text="Job text", profile=candidate_profile, job_id="custom-id", source="fixture"
    )

    assert parser.calls == [("Job text", "custom-id", "fixture")]
    assert retrieval.calls == [("req-1", 5), ("req-2", 5)]
    assert scorer.received is not None and len(scorer.received) == 2
    assert recommendation.matches == scorer.received
    assert report.job.parsed_requirements[1].requirement_id == "req-2"
    assert report.recommendation is Recommendation.APPLY
    assert report.positioning_strategy == POSITIONING_STRATEGY_PENDING
    assert report.strengths == report.gaps == report.unsupported_claims == []
    assert report.interview_topics == []
    assert candidate_profile == original_profile


def test_rejected_claim_aborts_before_scoring_and_names_requirement() -> None:
    scorer = ScorerSpy()
    case, *_ = use_case(
        ParserStub(job(requirement("req-rejected"))),
        validator=ValidatorStub(ClaimValidationResult.REJECTED),
        scorer=scorer,
    )

    with pytest.raises(RejectedClaimError, match=r"req-rejected.*test validation reason"):
        case.analyze(job_text="Job", profile=profile())

    assert scorer.received is None


def test_human_review_copies_match_and_reaches_recommendation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    case, _, matcher, scorer, blockers, recommendation = use_case(
        ParserStub(job(requirement("req-review"))),
        validator=ValidatorStub(ClaimValidationResult.HUMAN_REVIEW_REQUIRED),
    )

    with caplog.at_level("INFO"):
        report = case.analyze(job_text="Job", profile=profile())

    assert matcher.results[0].human_review_required is False
    assert scorer.received is not None and scorer.received[0].human_review_required is True
    assert blockers.received is not None and blockers.received[0].human_review_required is True
    assert recommendation.matches is not None
    assert recommendation.matches[0].human_review_required is True
    assert report.recommendation is Recommendation.CONSIDER
    assert report.metadata["human_review_required"] is True
    events = [record.msg for record in caplog.records if isinstance(record.msg, dict)]
    completed = next(event for event in events if event.get("event") == "analyze.completed")
    assert completed["human_review_count"] == 1
    assert completed["human_review_categories"] == ["TECHNOLOGY"]
    assert completed["total_score"] == 80
    assert completed["recommendation"] == "CONSIDER"
    assert completed["technical_score"] == 80
    assert completed["experience_score"] == 0
    assert completed["responsibility_score"] == 0
    assert completed["preference_score"] == 0
    assert completed["constraint_score"] == 0


def test_empty_requirements_abort_workflow() -> None:
    case, *_ = use_case(ParserStub(job()))
    with pytest.raises(NoRequirementsExtractedError, match="job-1"):
        case.analyze(job_text="Job", profile=profile())


def test_blockers_reach_recommendation_fit_score_and_metadata() -> None:
    confirmed = HardBlocker(blocker_type="LOCATION", reason="Confirmed conflict", confirmed=True)
    unresolved = HardBlocker(blocker_type="TRAVEL", reason="Travel unresolved", confirmed=False)
    recommendation = RecommendationSpy()
    case, *_ = use_case(
        ParserStub(job(requirement("req"))),
        blockers=BlockerStub([confirmed, unresolved]),
        recommendation=recommendation,
    )

    report = case.analyze(job_text="Job", profile=profile())

    assert recommendation.blockers == [confirmed, unresolved]
    assert report.fit_score.hard_blockers == [confirmed]
    assert report.risks == ["Confirmed conflict", "Travel unresolved"]
    assert len(cast(list[object], report.metadata["hard_blockers"])) == 2
    assert len(cast(list[object], report.metadata["confirmed_hard_blockers"])) == 1
    assert len(cast(list[object], report.metadata["unresolved_hard_blockers"])) == 1


def test_metadata_preserves_validations_recommendation_and_pending_state() -> None:
    case, *_ = use_case(ParserStub(job(requirement("req"))))
    report = case.analyze(job_text="Job", profile=profile())

    validations = cast(list[dict[str, object]], report.metadata["claim_validations"])
    assert validations[0]["result"] == "APPROVED"
    assert report.metadata["recommendation_reasons"] == ["deterministic recommendation reason"]
    assert report.metadata["must_coverage"] == 80
    assert report.metadata["report_generation_pending"] is True


@pytest.mark.parametrize(
    ("stage", "error"),
    [
        ("parser", RuntimeError("parser failed")),
        ("matcher", EvidenceMatchingValidationError("matcher failed")),
        ("scorer", FitScoringValidationError("scorer failed")),
    ],
)
def test_component_exceptions_are_propagated(stage: str, error: Exception) -> None:
    parser = ParserStub(job(requirement("req")), error=error if stage == "parser" else None)
    case, *_ = use_case(
        parser,
        matcher=MatcherStub(error if stage == "matcher" else None),
        scorer=ScorerSpy(error if stage == "scorer" else None),
    )

    with pytest.raises(type(error), match=str(error)):
        case.analyze(job_text="Job", profile=profile())


def test_job_id_context_covers_components_and_is_cleaned_after_success(
    caplog: pytest.LogCaptureFixture,
) -> None:
    observed_contexts: list[dict[str, object]] = []

    class ContextParser(ParserStub):
        def parse(self, job_text: str, *, job_id: str, source: str) -> JobAdvertisement:
            observed_contexts.append(structlog.contextvars.get_contextvars())
            record_model_call()
            record_model_call()
            return super().parse(job_text, job_id=job_id, source=source)

    class ContextRetrieval(RetrievalSpy):
        def retrieve(
            self, requirement: JobRequirement, profile: CandidateProfile, top_k: int = 5
        ) -> list[EvidenceCandidate]:
            observed_contexts.append(structlog.contextvars.get_contextvars())
            record_embedding_call()
            record_retry()
            return super().retrieve(requirement, profile, top_k)

    class ContextMatcher(MatcherStub):
        def match(
            self,
            requirement: JobRequirement,
            candidates: list[EvidenceCandidate],
            profile: CandidateProfile,
        ) -> RequirementMatch:
            observed_contexts.append(structlog.contextvars.get_contextvars())
            return super().match(requirement, candidates, profile)

    bind_context(request_id="request-kept")
    try:
        case, *_ = use_case(
            ContextParser(job(requirement("req"))),
            retrieval=ContextRetrieval(),
            matcher=ContextMatcher(),
        )
        with caplog.at_level("INFO"):
            case.analyze(job_text="sensitive job text", profile=profile(), job_id="correlated-job")

        assert observed_contexts
        assert all(context["job_id"] == "correlated-job" for context in observed_contexts)
        assert all(context["request_id"] == "request-kept" for context in observed_contexts)
        current = structlog.contextvars.get_contextvars()
        assert "job_id" not in current
        assert current["request_id"] == "request-kept"
        events = [record.msg for record in caplog.records if isinstance(record.msg, dict)]
        lifecycle = [
            event for event in events if str(event.get("event", "")).startswith("analyze.")
        ]
        assert [event["event"] for event in lifecycle] == ["analyze.started", "analyze.completed"]
        assert all(event["job_id"] == "correlated-job" for event in lifecycle)
        assert lifecycle[-1]["duration_ms"] >= 0
        assert lifecycle[-1]["model_call_count"] == 2
        assert lifecycle[-1]["embedding_call_count"] == 1
        assert lifecycle[-1]["retry_count"] == 1
        assert lifecycle[-1]["total_score"] == 80
        assert lifecycle[-1]["recommendation"] == "APPLY"
        assert "sensitive job text" not in str(events)
    finally:
        clear_context()


def test_job_id_context_is_cleaned_and_failed_event_is_correlated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    case, *_ = use_case(ParserStub(job(), error=RuntimeError("safe failure")))

    total_before = REGISTRY.get_sample_value("application_analysis_total") or 0.0
    failures_before = REGISTRY.get_sample_value("application_analysis_failures_total") or 0.0
    histogram_before = (
        REGISTRY.get_sample_value(
            "application_analysis_duration_seconds_count", {"status": "failure"}
        )
        or 0.0
    )
    with caplog.at_level("INFO"), pytest.raises(RuntimeError):
        case.analyze(job_text="private body", profile=profile(), job_id="failed-job")

    assert "job_id" not in structlog.contextvars.get_contextvars()
    events = [record.msg for record in caplog.records if isinstance(record.msg, dict)]
    failed = next(event for event in events if event.get("event") == "analyze.failed")
    assert failed["job_id"] == "failed-job"
    assert failed["duration_ms"] >= 0
    assert "private body" not in str(events)
    assert REGISTRY.get_sample_value("application_analysis_total") == total_before + 1
    assert REGISTRY.get_sample_value("application_analysis_failures_total") == failures_before + 1
    assert (
        REGISTRY.get_sample_value(
            "application_analysis_duration_seconds_count", {"status": "failure"}
        )
        == histogram_before + 1
    )
