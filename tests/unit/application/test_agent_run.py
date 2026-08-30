from collections.abc import Sequence
from typing import Any, cast

from structlog.testing import capture_logs

from application_agent.application import (
    AgentExecutionPolicy,
    AgentOrchestrator,
    AgentRunResult,
    AgentStateMachine,
    AnalysisFinalizer,
)
from application_agent.domain.enums import AgentPhase, ClaimValidationResult
from application_agent.domain.models import AgentActionCandidate, AgentState
from application_agent.errors import (
    AgentPlannerDecisionError,
    AgentToolCallLimitError,
)
from application_agent.hard_blockers import HardBlockerEvaluator
from application_agent.tools import ToolRegistry

from .test_agent_orchestrator import (
    RecommendationStub,
    requirement,
    setup_orchestrator,
)


class FirstActionPlanner:
    def __init__(self) -> None:
        self.call_count = 0
        self.selected: list[AgentActionCandidate] = []

    def plan_next_action(
        self,
        state: AgentState,
        actions: Sequence[AgentActionCandidate],
    ) -> AgentActionCandidate:
        del state
        self.call_count += 1
        selected = actions[0]
        self.selected.append(selected)
        return selected


def test_run_completes_full_happy_path_and_stops_planning() -> None:
    planner = FirstActionPlanner()
    orchestrator, registry, *_ = setup_orchestrator(cast(Any, planner))

    result = orchestrator.run(job_id="job-1", profile_id="profile-1", job_text="Job text")

    assert isinstance(result, AgentRunResult)
    assert result.state.phase is AgentPhase.COMPLETED
    assert result.state.final_report is not None
    assert result.context.analysis_id == "analysis-1"
    assert [name for name, _ in registry.invocations] == [
        "load_candidate_profile",
        "parse_job_advertisement",
        "search_candidate_evidence",
        "match_requirement",
        "validate_claims",
        "calculate_fit_score",
        "save_analysis",
    ]
    assert planner.call_count == len(registry.invocations)


def test_run_processes_multiple_requirements_with_legitimate_tool_reuse() -> None:
    planner = FirstActionPlanner()
    orchestrator, registry, *_ = setup_orchestrator(
        cast(Any, planner),
        requirements=[requirement("req-1"), requirement("req-2")],
    )

    result = orchestrator.run(job_id="job-1", profile_id="profile-1", job_text="Job text")

    assert result.state.phase is AgentPhase.COMPLETED
    names = [name for name, _ in registry.invocations]
    assert names.count("search_candidate_evidence") == 2
    assert names.count("match_requirement") == 2
    assert names.count("validate_claims") == 2
    assert result.state.tool_call_count == 10
    assert result.state.tool_call_count <= AgentExecutionPolicy(registry).max_tool_calls(
        result.state
    )


def test_review_run_continues_other_requirements_and_completes_with_review() -> None:
    planner = FirstActionPlanner()
    orchestrator, registry, *_ = setup_orchestrator(
        cast(Any, planner),
        validation=ClaimValidationResult.HUMAN_REVIEW_REQUIRED,
        requirements=[requirement("req-1"), requirement("req-2")],
    )

    result = orchestrator.run(job_id="job-1", profile_id="profile-1", job_text="Job text")

    assert result.state.phase is AgentPhase.COMPLETED_WITH_REVIEW
    assert len(result.context.human_review_requests) == 2
    assert [name for name, _ in registry.invocations].count("request_human_review") == 2


def test_rejected_run_stops_without_scoring_or_save() -> None:
    planner = FirstActionPlanner()
    orchestrator, registry, *_ = setup_orchestrator(
        cast(Any, planner), validation=ClaimValidationResult.REJECTED
    )

    result = orchestrator.run(job_id="job-1", profile_id="profile-1", job_text="Job text")

    assert result.state.phase is AgentPhase.REJECTED
    names = [name for name, _ in registry.invocations]
    assert "calculate_fit_score" not in names
    assert "save_analysis" not in names
    assert planner.call_count == len(names)


def test_transient_tool_failure_retries_same_action_without_planner() -> None:
    planner = FirstActionPlanner()
    orchestrator, registry, *_ = setup_orchestrator(
        cast(Any, planner),
        retrieval_error=RuntimeError("private transient error"),
        retrieval_failures=1,
    )

    result = orchestrator.run(job_id="job-1", profile_id="profile-1", job_text="Job text")

    assert result.state.phase is AgentPhase.COMPLETED
    search_records = [
        item
        for item in result.state.tool_call_history
        if item.tool_name == "search_candidate_evidence"
    ]
    assert [item.outcome.value for item in search_records] == ["FAILED", "SUCCEEDED"]
    assert [name for name, _ in registry.invocations].count("search_candidate_evidence") == 2
    assert [item.tool_name for item in planner.selected].count("search_candidate_evidence") == 1


def test_exhausted_retry_fails_after_exactly_two_attempts() -> None:
    planner = FirstActionPlanner()
    orchestrator, registry, *_ = setup_orchestrator(
        cast(Any, planner),
        retrieval_error=RuntimeError("private persistent error"),
        retrieval_failures=-1,
    )

    result = orchestrator.run(job_id="job-1", profile_id="profile-1", job_text="Job text")

    assert result.state.phase is AgentPhase.FAILED
    records = [
        item
        for item in result.state.tool_call_history
        if item.tool_name == "search_candidate_evidence"
    ]
    assert [item.outcome.value for item in records] == ["FAILED", "FAILED"]
    assert [name for name, _ in registry.invocations].count("search_candidate_evidence") == 2


def test_processing_failure_after_save_does_not_retry_write() -> None:
    class FailingCompletionStateMachine(AgentStateMachine):
        def transition(self, state: AgentState, target: AgentPhase) -> AgentState:
            if state.phase is AgentPhase.READY_TO_PERSIST and target is AgentPhase.COMPLETED:
                raise RuntimeError("controlled processing failure")
            return super().transition(state, target)

    planner = FirstActionPlanner()
    orchestrator, registry, retriever, matcher, scorer, saver = setup_orchestrator(
        cast(Any, planner)
    )
    orchestrator = AgentOrchestrator(
        planner=cast(Any, planner),
        execution_policy=AgentExecutionPolicy(registry),
        state_machine=FailingCompletionStateMachine(),
        registry=registry,
        analysis_finalizer=AnalysisFinalizer(
            HardBlockerEvaluator(), cast(Any, RecommendationStub())
        ),
    )
    del retriever, matcher, scorer

    result = orchestrator.run(job_id="job-1", profile_id="profile-1", job_text="Job text")

    assert result.state.phase is AgentPhase.FAILED
    assert saver.calls == 1
    save_records = [
        item for item in result.state.tool_call_history if item.tool_name == "save_analysis"
    ]
    assert len(save_records) == 1
    assert save_records[0].outcome.value == "SUCCEEDED"


def test_planner_failure_limit_and_successful_step_reset() -> None:
    class IntermittentPlanner(FirstActionPlanner):
        def __init__(self, always_fail: bool = False) -> None:
            super().__init__()
            self.always_fail = always_fail
            self.fail_next = True

        def plan_next_action(
            self,
            state: AgentState,
            actions: Sequence[AgentActionCandidate],
        ) -> AgentActionCandidate:
            self.call_count += 1
            if self.always_fail or self.fail_next:
                self.fail_next = False
                raise AgentPlannerDecisionError("controlled decision failure")
            self.fail_next = True
            selected = actions[0]
            self.selected.append(selected)
            return selected

    recoverable = IntermittentPlanner()
    orchestrator, *_ = setup_orchestrator(cast(Any, recoverable))
    completed = orchestrator.run(job_id="job-1", profile_id="profile-1", job_text="Job text")
    assert completed.state.phase is AgentPhase.COMPLETED

    failing = IntermittentPlanner(always_fail=True)
    orchestrator, registry, *_ = setup_orchestrator(cast(Any, failing))
    failed = orchestrator.run(job_id="job-1", profile_id="profile-1", job_text="Job text")
    assert failed.state.phase is AgentPhase.FAILED
    assert failing.call_count == 2
    assert failed.state.tool_call_count == 0
    assert registry.invocations == []


def test_dead_end_and_policy_limit_fail_without_tool_call() -> None:
    planner = FirstActionPlanner()
    empty_registry = ToolRegistry()
    dead_end = AgentOrchestrator(
        planner=cast(Any, planner),
        execution_policy=AgentExecutionPolicy(empty_registry),
        state_machine=AgentStateMachine(),
        registry=empty_registry,
        analysis_finalizer=AnalysisFinalizer(
            HardBlockerEvaluator(), cast(Any, RecommendationStub())
        ),
    ).run(job_id="job-1", profile_id="profile-1", job_text="Job text")
    assert dead_end.state.phase is AgentPhase.FAILED
    assert dead_end.state.tool_call_count == 0
    assert planner.call_count == 0

    class LimitPolicy(AgentExecutionPolicy):
        def available_actions(self, state: AgentState) -> tuple[AgentActionCandidate, ...]:
            del state
            return (AgentActionCandidate(tool_name="load_candidate_profile"),)

        def assert_call_allowed(self, *args: Any, **kwargs: Any) -> str:
            del args, kwargs
            raise AgentToolCallLimitError("controlled limit")

    source_orchestrator, registry, *_ = setup_orchestrator(cast(Any, FirstActionPlanner()))
    del source_orchestrator
    limited = AgentOrchestrator(
        planner=cast(Any, FirstActionPlanner()),
        execution_policy=LimitPolicy(registry),
        state_machine=AgentStateMachine(),
        registry=registry,
        analysis_finalizer=AnalysisFinalizer(
            HardBlockerEvaluator(), cast(Any, RecommendationStub())
        ),
    ).run(job_id="job-1", profile_id="profile-1", job_text="Job text")
    assert limited.state.phase is AgentPhase.FAILED
    assert limited.state.tool_call_count == 0
    assert registry.invocations == []


def test_run_logs_are_structured_and_exclude_sensitive_payloads() -> None:
    planner = FirstActionPlanner()
    orchestrator, *_ = setup_orchestrator(cast(Any, planner))

    with capture_logs() as events:
        result = orchestrator.run(
            job_id="job-1",
            profile_id="profile-1",
            job_text="TOP-SECRET-JOB-TEXT",
        )

    serialized = str(events)
    assert result.state.phase is AgentPhase.COMPLETED
    assert "agent.run.started" in serialized
    assert "agent.run.completed" in serialized
    assert "agent.tool.started" in serialized
    assert "agent.tool.succeeded" in serialized
    assert "TOP-SECRET-JOB-TEXT" not in serialized
    assert "argument_fingerprint" not in serialized
    assert "tool_call_history" not in serialized
    assert "reasoning" not in serialized
