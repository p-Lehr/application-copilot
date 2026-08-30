from collections.abc import Sequence
from typing import Any, cast

import pytest

from application_agent.application import (
    AgentExecutionPolicy,
    AgentOrchestrator,
    AgentRunContext,
    AgentStateMachine,
    AgentStepExecutionError,
    AnalysisFinalizer,
)
from application_agent.domain.enums import (
    AgentPhase,
    ClaimValidationResult,
    Recommendation,
    RequirementCategory,
    RequirementObligation,
    RequirementProgressStatus,
    VerificationStatus,
)
from application_agent.domain.models import (
    AgentActionCandidate,
    AgentState,
    CandidateProfile,
    ClaimValidation,
    EvidenceCandidate,
    FitScore,
    JobAdvertisement,
    JobRequirement,
    RecommendationDecision,
    RequirementMatch,
    RequirementProgress,
    RolePreferences,
)
from application_agent.errors import (
    AgentOrchestrationError,
    AgentPlannerDecisionError,
    AgentToolCallNotAllowedError,
)
from application_agent.hard_blockers import HardBlockerEvaluator
from application_agent.metrics import AgentMetrics
from application_agent.tools import ToolRegistry, build_tool_registry


def requirement(requirement_id: str = "req-1") -> JobRequirement:
    return JobRequirement(
        requirement_id=requirement_id,
        description="Python",
        normalized_name="python",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="Python",
    )


def profile() -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Engineer",
        role_preferences=RolePreferences(),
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


class QueuePlanner:
    def __init__(self, *tool_names: str) -> None:
        self.tool_names = list(tool_names)
        self.received_actions: list[tuple[AgentActionCandidate, ...]] = []
        self.received_states: list[AgentState] = []

    def plan_next_action(
        self,
        state: AgentState,
        actions: Sequence[AgentActionCandidate],
    ) -> AgentActionCandidate:
        self.received_states.append(state)
        self.received_actions.append(tuple(actions))
        selected = self.tool_names.pop(0)
        return next(item for item in actions if item.tool_name == selected)


class ProfileRepositoryStub:
    def get_by_profile_id(self, profile_id: str) -> CandidateProfile | None:
        return profile() if profile_id == "profile-1" else None


class ParserStub:
    def __init__(self, requirements: list[JobRequirement] | None = None) -> None:
        self.requirements = requirements or [requirement()]
        self.calls: list[tuple[str, str]] = []

    def parse(
        self,
        job_text: str,
        *,
        job_id: str = "parsed_job",
        source: str = "provided_text",
    ) -> JobAdvertisement:
        self.calls.append((job_id, job_text))
        return JobAdvertisement(
            job_id=job_id,
            title="Engineer",
            company="Example",
            raw_text=job_text,
            source=source,
            parsed_requirements=self.requirements,
        )


class RetrieverStub:
    def __init__(
        self,
        error: Exception | None = None,
        failures_remaining: int = 0,
    ) -> None:
        self.error = error
        self.failures_remaining = failures_remaining
        self.calls: list[tuple[str, int]] = []

    def retrieve(
        self,
        requirement: JobRequirement,
        profile: CandidateProfile,
        top_k: int = 5,
    ) -> list[EvidenceCandidate]:
        del profile
        self.calls.append((requirement.requirement_id, top_k))
        if self.error is not None and (
            self.failures_remaining > 0 or self.failures_remaining == -1
        ):
            if self.failures_remaining > 0:
                self.failures_remaining -= 1
            raise self.error
        return [
            EvidenceCandidate(evidence_id=f"ev-{index}", score=10 - index) for index in range(7)
        ]


class MatcherStub:
    def __init__(self) -> None:
        self.received: list[EvidenceCandidate] = []

    def match(
        self,
        requirement: JobRequirement,
        candidates: list[EvidenceCandidate],
        profile: CandidateProfile,
    ) -> RequirementMatch:
        del profile
        self.received = list(candidates)
        return RequirementMatch(
            requirement_id=requirement.requirement_id,
            status=VerificationStatus.VERIFIED,
            evidence_ids=[item.evidence_id for item in candidates],
            confidence=0.9,
            explanation="Supported",
        )


class ValidatorStub:
    def __init__(self, result: ClaimValidationResult) -> None:
        self.result = result

    def validate(self, match: RequirementMatch, profile: CandidateProfile) -> ClaimValidation:
        del profile
        return ClaimValidation(
            requirement_id=match.requirement_id,
            result=self.result,
            reasons=["Controlled validation reason"],
        )


class ScorerStub:
    def __init__(self) -> None:
        self.result = fit_score()
        self.received_matches: list[RequirementMatch] = []

    def score(
        self,
        requirements: list[JobRequirement],
        matches: list[RequirementMatch],
    ) -> FitScore:
        assert requirements
        self.received_matches = list(matches)
        return self.result


class SaverStub:
    def __init__(self) -> None:
        self.calls = 0

    def save(self, *, profile: CandidateProfile, report: Any) -> str:
        assert profile.profile_id == "profile-1"
        assert report.recommendation is Recommendation.APPLY
        self.calls += 1
        return "analysis-1"


class RecommendationStub:
    def recommend(
        self,
        fit_score: FitScore,
        hard_blockers: list[Any],
        matches: list[RequirementMatch],
    ) -> RecommendationDecision:
        del hard_blockers, matches
        return RecommendationDecision(
            recommendation=Recommendation.APPLY,
            total_score=fit_score.total_score,
            must_coverage=80,
            reasons=["Deterministic"],
        )


class SpyRegistry(ToolRegistry):
    def __init__(self, source: ToolRegistry) -> None:
        super().__init__()
        for name in source.names():
            self.register(source.get(name))
        self.invocations: list[tuple[str, dict[str, object]]] = []

    def invoke(self, tool_name: str, arguments: Any) -> Any:
        self.invocations.append((tool_name, dict(arguments)))
        return super().invoke(tool_name, arguments)


def setup_orchestrator(
    planner: QueuePlanner,
    *,
    validation: ClaimValidationResult = ClaimValidationResult.APPROVED,
    retrieval_error: Exception | None = None,
    retrieval_failures: int = -1,
    requirements: list[JobRequirement] | None = None,
    metrics: AgentMetrics | None = None,
) -> tuple[AgentOrchestrator, SpyRegistry, RetrieverStub, MatcherStub, ScorerStub, SaverStub]:
    retriever = RetrieverStub(retrieval_error, retrieval_failures)
    matcher = MatcherStub()
    scorer = ScorerStub()
    saver = SaverStub()
    registry = SpyRegistry(
        build_tool_registry(
            profile_repository=cast(Any, ProfileRepositoryStub()),
            parser=ParserStub(requirements),
            retriever=retriever,
            evidence_matcher=matcher,
            claim_validator=ValidatorStub(validation),
            fit_scorer=scorer,
            save_analysis=saver,
        )
    )
    policy = AgentExecutionPolicy(registry)
    finalizer = AnalysisFinalizer(HardBlockerEvaluator(), cast(Any, RecommendationStub()))
    orchestrator_kwargs: dict[str, object] = {}
    if metrics is not None:
        orchestrator_kwargs["metrics"] = metrics
    orchestrator = AgentOrchestrator(
        planner=planner,
        execution_policy=policy,
        state_machine=AgentStateMachine(),
        registry=registry,
        analysis_finalizer=finalizer,
        **cast(Any, orchestrator_kwargs),
    )
    return orchestrator, registry, retriever, matcher, scorer, saver


def prepare(
    orchestrator: AgentOrchestrator,
) -> tuple[AgentState, AgentRunContext]:
    started = orchestrator.start(
        job_id="job-1", profile_id="profile-1", job_text="private job text"
    )
    loaded = orchestrator.step(state=started.state, context=started.context)
    parsed = orchestrator.step(state=loaded.state, context=loaded.context)
    return parsed.state, parsed.context


def test_start_transitions_initialized_to_preparing() -> None:
    orchestrator, *_ = setup_orchestrator(QueuePlanner())

    result = orchestrator.start(job_id="job-1", profile_id="profile-1", job_text="Job text")

    assert result.state.phase is AgentPhase.PREPARING
    assert result.state.tool_call_count == 0
    assert result.context.profile_id == "profile-1"


def test_preparation_uses_registry_and_transitions_only_after_both_tools() -> None:
    planner = QueuePlanner("load_candidate_profile", "parse_job_advertisement")
    orchestrator, registry, *_ = setup_orchestrator(planner)
    started = orchestrator.start(
        job_id="job-1", profile_id="profile-1", job_text="private job text"
    )

    loaded = orchestrator.step(state=started.state, context=started.context)
    assert loaded.context.candidate_profile == profile()
    assert loaded.context.job_advertisement is None
    assert loaded.state.phase is AgentPhase.PREPARING

    parsed = orchestrator.step(state=loaded.state, context=loaded.context)
    assert parsed.state.phase is AgentPhase.ANALYZING_REQUIREMENTS
    assert parsed.state.parsed_requirements == [requirement()]
    assert parsed.state.requirement_progress[0].status is RequirementProgressStatus.PENDING
    assert [name for name, _ in registry.invocations] == [
        "load_candidate_profile",
        "parse_job_advertisement",
    ]
    assert parsed.state.tool_call_count == 2
    assert all(record.outcome.value == "SUCCEEDED" for record in parsed.state.tool_call_history)
    assert planner.received_actions[0] == (
        AgentActionCandidate(tool_name="load_candidate_profile"),
        AgentActionCandidate(tool_name="parse_job_advertisement"),
    )


def test_requirement_path_builds_arguments_and_caps_match_candidates_at_five() -> None:
    planner = QueuePlanner(
        "load_candidate_profile",
        "parse_job_advertisement",
        "search_candidate_evidence",
        "match_requirement",
    )
    orchestrator, registry, retriever, matcher, *_ = setup_orchestrator(planner)
    state, context = prepare(orchestrator)

    searched = orchestrator.step(state=state, context=context)
    assert (
        searched.state.requirement_progress[0].status
        is RequirementProgressStatus.EVIDENCE_RETRIEVED
    )
    assert len(searched.context.evidence_candidates["req-1"]) == 7
    assert retriever.calls == [("req-1", 10)]

    matched = orchestrator.step(state=searched.state, context=searched.context)
    assert matched.state.requirement_progress[0].status is RequirementProgressStatus.MATCHED
    assert matched.state.matches[0].requirement_id == "req-1"
    assert [item.evidence_id for item in matcher.received] == [
        "ev-0",
        "ev-1",
        "ev-2",
        "ev-3",
        "ev-4",
    ]
    assert [name for name, _ in registry.invocations[-2:]] == [
        "search_candidate_evidence",
        "match_requirement",
    ]


def test_approved_validation_transitions_to_ready_for_scoring() -> None:
    planner = QueuePlanner(
        "load_candidate_profile",
        "parse_job_advertisement",
        "search_candidate_evidence",
        "match_requirement",
        "validate_claims",
    )
    orchestrator, *_ = setup_orchestrator(planner)
    state, context = prepare(orchestrator)
    searched = orchestrator.step(state=state, context=context)
    matched = orchestrator.step(state=searched.state, context=searched.context)

    validated = orchestrator.step(state=matched.state, context=matched.context)

    assert validated.state.requirement_progress[0].status is RequirementProgressStatus.VALIDATED
    assert validated.state.phase is AgentPhase.READY_FOR_SCORING
    assert validated.context.claim_validations["req-1"].result is ClaimValidationResult.APPROVED


def test_review_validation_requires_review_tool_and_then_allows_scoring() -> None:
    planner = QueuePlanner(
        "load_candidate_profile",
        "parse_job_advertisement",
        "search_candidate_evidence",
        "match_requirement",
        "validate_claims",
        "request_human_review",
    )
    orchestrator, *_ = setup_orchestrator(
        planner, validation=ClaimValidationResult.HUMAN_REVIEW_REQUIRED
    )
    state, context = prepare(orchestrator)
    searched = orchestrator.step(state=state, context=context)
    matched = orchestrator.step(state=searched.state, context=searched.context)
    validated = orchestrator.step(state=matched.state, context=matched.context)

    assert validated.state.phase is AgentPhase.ANALYZING_REQUIREMENTS
    assert (
        validated.state.requirement_progress[0].status is RequirementProgressStatus.REVIEW_REQUIRED
    )
    assert validated.state.matches[0].human_review_required
    reviewed = orchestrator.step(state=validated.state, context=validated.context)

    assert reviewed.state.phase is AgentPhase.READY_FOR_SCORING
    assert len(reviewed.context.human_review_requests) == 1


def test_review_call_is_not_repeated_and_other_requirement_remains_available() -> None:
    requirements = [requirement("req-1"), requirement("req-2")]
    planner = QueuePlanner(
        "load_candidate_profile",
        "parse_job_advertisement",
        "search_candidate_evidence",
        "match_requirement",
        "validate_claims",
        "request_human_review",
    )
    orchestrator, registry, *_ = setup_orchestrator(
        planner,
        validation=ClaimValidationResult.HUMAN_REVIEW_REQUIRED,
        requirements=requirements,
    )
    state, context = prepare(orchestrator)
    for _ in range(4):
        result = orchestrator.step(state=state, context=context)
        state, context = result.state, result.context

    actions = AgentExecutionPolicy(registry).available_actions(state)

    assert state.phase is AgentPhase.ANALYZING_REQUIREMENTS
    assert actions == (
        AgentActionCandidate(tool_name="search_candidate_evidence", target_requirement_id="req-2"),
    )


def test_rejected_validation_is_fail_closed() -> None:
    planner = QueuePlanner(
        "load_candidate_profile",
        "parse_job_advertisement",
        "search_candidate_evidence",
        "match_requirement",
        "validate_claims",
    )
    orchestrator, *_ = setup_orchestrator(planner, validation=ClaimValidationResult.REJECTED)
    state, context = prepare(orchestrator)
    searched = orchestrator.step(state=state, context=context)
    matched = orchestrator.step(state=searched.state, context=searched.context)

    rejected = orchestrator.step(state=matched.state, context=matched.context)

    assert rejected.state.phase is AgentPhase.REJECTED
    assert rejected.state.requirement_progress[0].status is RequirementProgressStatus.REJECTED


def test_scoring_reuses_finalizer_and_creates_report_before_persistence() -> None:
    planner = QueuePlanner(
        "load_candidate_profile",
        "parse_job_advertisement",
        "search_candidate_evidence",
        "match_requirement",
        "validate_claims",
        "calculate_fit_score",
    )
    orchestrator, *_rest, scorer, _ = setup_orchestrator(planner)
    state, context = prepare(orchestrator)
    for _ in range(3):
        result = orchestrator.step(state=state, context=context)
        state, context = result.state, result.context

    scored = orchestrator.step(state=state, context=context)

    assert scored.context.fit_score is scorer.result
    assert scored.state.phase is AgentPhase.READY_TO_PERSIST
    assert scored.state.final_report is not None
    assert scored.state.final_report.recommendation is Recommendation.APPLY
    assert scorer.received_matches == list(scored.state.matches)


@pytest.mark.parametrize(
    ("validation", "expected_phase"),
    [
        (ClaimValidationResult.APPROVED, AgentPhase.COMPLETED),
        (
            ClaimValidationResult.HUMAN_REVIEW_REQUIRED,
            AgentPhase.COMPLETED_WITH_REVIEW,
        ),
    ],
)
def test_successful_save_completes_with_correct_review_state(
    validation: ClaimValidationResult,
    expected_phase: AgentPhase,
) -> None:
    sequence = [
        "load_candidate_profile",
        "parse_job_advertisement",
        "search_candidate_evidence",
        "match_requirement",
        "validate_claims",
    ]
    if validation is ClaimValidationResult.HUMAN_REVIEW_REQUIRED:
        sequence.append("request_human_review")
    sequence.extend(["calculate_fit_score", "save_analysis"])
    orchestrator, _registry, _retriever, _matcher, _scorer, saver = setup_orchestrator(
        QueuePlanner(*sequence), validation=validation
    )
    result = orchestrator.start(job_id="job-1", profile_id="profile-1", job_text="Job text")
    for _ in sequence:
        result = orchestrator.step(state=result.state, context=result.context)

    assert result.state.phase is expected_phase
    assert result.context.analysis_id == "analysis-1"
    assert saver.calls == 1


def test_failed_invocation_records_once_and_preserves_progress_for_later_retry() -> None:
    planner = QueuePlanner(
        "load_candidate_profile",
        "parse_job_advertisement",
        "search_candidate_evidence",
    )
    orchestrator, registry, *_ = setup_orchestrator(
        planner, retrieval_error=RuntimeError("private adapter failure")
    )
    state, context = prepare(orchestrator)

    with pytest.raises(AgentStepExecutionError) as captured:
        orchestrator.step(state=state, context=context)

    failed = captured.value.state
    assert failed.requirement_progress[0].status is RequirementProgressStatus.PENDING
    assert failed.tool_call_count == state.tool_call_count + 1
    assert failed.tool_call_history[-1].outcome.value == "FAILED"
    assert len(registry.invocations) == 3
    policy = AgentExecutionPolicy(registry)
    assert policy.available_actions(failed) == (
        AgentActionCandidate(tool_name="search_candidate_evidence", target_requirement_id="req-1"),
    )


def test_policy_rejection_and_planner_error_do_not_create_history_or_invoke() -> None:
    class InvalidPlanner:
        def plan_next_action(
            self,
            state: AgentState,
            actions: Sequence[AgentActionCandidate],
        ) -> AgentActionCandidate:
            del state, actions
            return AgentActionCandidate(
                tool_name="load_candidate_profile", target_requirement_id="req-1"
            )

    orchestrator, registry, *_ = setup_orchestrator(cast(Any, InvalidPlanner()))
    started = orchestrator.start(job_id="job-1", profile_id="profile-1", job_text="Job text")
    with pytest.raises(AgentToolCallNotAllowedError):
        orchestrator.step(state=started.state, context=started.context)
    assert started.state.tool_call_count == 0
    assert registry.invocations == []

    class FailingPlanner:
        def plan_next_action(
            self,
            state: AgentState,
            actions: Sequence[AgentActionCandidate],
        ) -> AgentActionCandidate:
            del state, actions
            raise AgentPlannerDecisionError("controlled planner failure")

    orchestrator, registry, *_ = setup_orchestrator(cast(Any, FailingPlanner()))
    started = orchestrator.start(job_id="job-1", profile_id="profile-1", job_text="Job text")
    with pytest.raises(AgentPlannerDecisionError):
        orchestrator.step(state=started.state, context=started.context)
    assert started.state.tool_call_count == 0
    assert registry.invocations == []


def test_missing_artifact_aborts_before_invocation_and_history() -> None:
    planner = QueuePlanner("search_candidate_evidence")
    orchestrator, registry, *_ = setup_orchestrator(planner)
    state = AgentState(
        job_id="job-1",
        phase=AgentPhase.ANALYZING_REQUIREMENTS,
        parsed_requirements=[requirement()],
        requirement_progress=[RequirementProgress(requirement_id="req-1")],
    )
    context = AgentRunContext(profile_id="profile-1", job_text="Job text")

    with pytest.raises(AgentOrchestrationError, match="profile"):
        orchestrator.step(state=state, context=context)

    assert state.tool_call_count == 0
    assert registry.invocations == []
