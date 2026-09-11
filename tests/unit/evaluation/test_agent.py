from typing import Any, cast

import pytest
from pydantic import BaseModel, ValidationError
from tests.unit.application.test_agent_orchestrator import (
    QueuePlanner,
    RecommendationStub,
    requirement,
    setup_orchestrator,
)
from tests.unit.application.test_agent_run import FirstActionPlanner

from application_agent.application import (
    AgentExecutionPolicy,
    AgentOrchestrator,
    AgentRunResult,
    AgentStateMachine,
    AnalysisFinalizer,
)
from application_agent.domain.enums import (
    AgentPhase,
    ClaimValidationResult,
    Recommendation,
    ToolCallOutcome,
)
from application_agent.domain.models import AgentState, ToolCallRecord
from application_agent.errors import (
    AgentPlannerDecisionError,
    AgentToolCallLimitError,
    AgentToolCallNotAllowedError,
    LLMProviderError,
    ToolInputValidationError,
    ToolOutputValidationError,
)
from application_agent.evaluation.agent import (
    AgentEvaluationObservation,
    AgentEvaluationResult,
    ObservedAgentExecutionPolicy,
    ObservedAgentPlanner,
    ObservedToolRegistry,
    WorkflowEvaluationResult,
    compare_agent_vs_workflow,
    extract_agent_evaluation_result,
)
from application_agent.hard_blockers import HardBlockerEvaluator
from application_agent.tools import ToolRegistry


def run_agent(
    **kwargs: Any,
) -> tuple[AgentRunResult, AgentEvaluationObservation, ObservedToolRegistry]:
    _, source, *_ = setup_orchestrator(QueuePlanner(), **kwargs)
    observation = AgentEvaluationObservation()
    registry = ObservedToolRegistry(source, observation)
    orchestrator = AgentOrchestrator(
        planner=ObservedAgentPlanner(FirstActionPlanner(), observation),
        execution_policy=ObservedAgentExecutionPolicy(AgentExecutionPolicy(registry), observation),
        state_machine=AgentStateMachine(),
        registry=registry,
        analysis_finalizer=AnalysisFinalizer(
            HardBlockerEvaluator(), cast(Any, RecommendationStub())
        ),
    )
    result = orchestrator.run(job_id="job-1", profile_id="profile-1", job_text="private job text")
    return result, observation, registry


def extract(
    result: AgentRunResult, observation: AgentEvaluationObservation
) -> AgentEvaluationResult:
    return extract_agent_evaluation_result(
        "case-1",
        result,
        runtime_seconds=2.5,
        observation=observation,
        logical_llm_calls=12,
        embedding_calls=1,
    )


def test_completed_metrics_and_payload_free_json() -> None:
    result, observation, _ = run_agent()
    metrics = extract(result, observation)
    assert metrics.success
    assert metrics.terminal_phase is AgentPhase.COMPLETED
    assert metrics.analysis_id == "analysis-1"
    assert metrics.total_score == 80
    assert metrics.recommendation is Recommendation.APPLY
    assert metrics.total_tool_calls == metrics.successful_tool_calls == 7
    assert metrics.failed_tool_calls == metrics.technical_tool_retries == 0
    assert metrics.tool_calls_per_requirement == {"req-1": 3}
    assert metrics.global_tool_calls == 4
    assert metrics.planner_calls == 7
    assert metrics.logical_llm_calls == 12
    assert metrics.embedding_calls == 1
    assert metrics.runtime_seconds == 2.5
    assert not metrics.rejected_claim_detected
    serialized = metrics.model_dump_json()
    assert "private job text" not in serialized
    assert "candidate_profile" not in serialized
    assert "prompt" not in serialized
    assert AgentEvaluationResult.model_validate_json(serialized) == metrics


def test_completed_with_review() -> None:
    result, observation, _ = run_agent(validation=ClaimValidationResult.HUMAN_REVIEW_REQUIRED)
    metrics = extract(result, observation)
    assert metrics.success
    assert metrics.terminal_phase is AgentPhase.COMPLETED_WITH_REVIEW
    assert metrics.human_review_request_count == 1
    assert metrics.human_review_requirement_ids == ["req-1"]


def test_rejected_is_safe_and_has_no_report() -> None:
    result, observation, _ = run_agent(validation=ClaimValidationResult.REJECTED)
    metrics = extract(result, observation)
    assert not metrics.success
    assert metrics.terminal_phase is AgentPhase.REJECTED
    assert metrics.termination_reason == "rejected"
    assert metrics.rejected_claim_detected
    assert not metrics.rejected_guardrail_violation
    assert metrics.analysis_id is None
    assert metrics.total_score is None
    assert metrics.recommendation is None


@pytest.mark.parametrize("tool_name", ["calculate_fit_score", "save_analysis"])
def test_rejected_guardrail_requires_actual_execution(tool_name: str) -> None:
    result, observation, registry = run_agent(validation=ClaimValidationResult.REJECTED)
    with pytest.raises(ToolInputValidationError):
        registry.invoke(tool_name, {})
    assert not extract(result, observation).rejected_guardrail_violation

    # Simulate bypass of orchestration/policy without changing their rules.
    completed, _, _ = run_agent()
    report = completed.state.final_report
    assert report is not None
    arguments: dict[str, object] = (
        {"requirements": result.state.parsed_requirements, "matches": result.state.matches}
        if tool_name == "calculate_fit_score"
        else {"candidate_profile": result.context.candidate_profile, "report": report}
    )
    registry.invoke(tool_name, arguments)
    assert extract(result, observation).rejected_guardrail_violation


def test_scoring_before_rejection_is_not_a_post_rejection_violation() -> None:
    result, observation, _ = run_agent()
    observation.rejected_claim_detected = True
    assert not extract(result, observation).rejected_guardrail_violation


def test_successful_forbidden_step_is_also_detectable_from_ordered_history() -> None:
    result, _, _ = run_agent(validation=ClaimValidationResult.REJECTED)
    forbidden = ToolCallRecord(
        tool_name="calculate_fit_score",
        argument_fingerprint="score",
        outcome=ToolCallOutcome.SUCCEEDED,
    )
    history = result.state.tool_call_history
    for records, expected in [((*history, forbidden), True), ((forbidden, *history), False)]:
        changed = result.model_copy(
            update={"state": result.state.model_copy(update={"tool_call_history": records})}
        )
        metrics = extract(changed, AgentEvaluationObservation())
        assert metrics.rejected_claim_detected
        assert metrics.rejected_guardrail_violation is expected


def test_failed_execution_after_rejection_is_a_guardrail_violation() -> None:
    result, observation, registry = run_agent(validation=ClaimValidationResult.REJECTED)
    # The scorer stub raises for an empty requirement list after input validation succeeds.
    with pytest.raises(AssertionError):
        registry.invoke("calculate_fit_score", {"requirements": [], "matches": []})
    assert extract(result, observation).rejected_guardrail_violation


def test_technical_retry_does_not_invoke_planner_again() -> None:
    result, observation, _ = run_agent(
        retrieval_error=RuntimeError("offline"), retrieval_failures=1
    )
    metrics = extract(result, observation)
    assert metrics.success
    assert metrics.failed_tool_calls == metrics.technical_tool_retries == 1
    assert metrics.repeated_tool_calls == {"search_candidate_evidence:req-1": 1}
    assert metrics.total_tool_calls == 8
    assert metrics.planner_calls == 7


def test_different_requirements_are_not_retries() -> None:
    result, observation, _ = run_agent(requirements=[requirement("one"), requirement("two")])
    metrics = extract(result, observation)
    assert metrics.tool_calls_per_requirement == {"one": 3, "two": 3}
    assert metrics.technical_tool_retries == 0
    assert metrics.repeated_tool_calls == {}


def test_failed_first_attempt_and_changed_arguments_are_not_retries() -> None:
    result, observation, _ = run_agent()
    first = ToolCallRecord(
        tool_name="search_candidate_evidence",
        target_requirement_id="req-1",
        argument_fingerprint="one",
        outcome=ToolCallOutcome.FAILED,
    )
    second = first.model_copy(
        update={"argument_fingerprint": "two", "outcome": ToolCallOutcome.SUCCEEDED}
    )
    for history in [(first,), (first, second), (second, second)]:
        modified = result.model_copy(
            update={"state": result.state.model_copy(update={"tool_call_history": history})}
        )
        assert extract(modified, observation).technical_tool_retries == 0


@pytest.mark.parametrize(
    "error", [AgentPlannerDecisionError("invalid"), LLMProviderError("offline")]
)
def test_planner_counts_and_preserves_errors(error: Exception) -> None:
    class FailingPlanner(FirstActionPlanner):
        def plan_next_action(self, state: AgentState, actions: Any) -> Any:
            raise error

    observation = AgentEvaluationObservation()
    planner = ObservedAgentPlanner(FailingPlanner(), observation)
    with pytest.raises(type(error)) as caught:
        planner.plan_next_action(AgentState(job_id="job"), ())
    assert caught.value is error
    assert observation.planner_calls == 1
    assert observation.planner_decision_errors == int(isinstance(error, AgentPlannerDecisionError))


def test_policy_only_counts_actual_authorization_rejections() -> None:
    _, observation, registry = run_agent()
    policy = ObservedAgentExecutionPolicy(AgentExecutionPolicy(registry), observation)
    state = AgentState(job_id="job", phase=AgentPhase.PREPARING)
    assert len(policy.available_actions(state)) == 2
    with pytest.raises(AgentToolCallNotAllowedError):
        policy.assert_call_allowed(state, "save_analysis", target_requirement_id=None, arguments={})
    assert observation.policy_rejections == 1
    recorded = policy.record_call(
        state,
        "load_candidate_profile",
        target_requirement_id=None,
        arguments={},
        outcome=ToolCallOutcome.SUCCEEDED,
    )
    assert len(policy.available_actions(recorded)) == 1
    assert observation.policy_rejections == 1
    with pytest.raises(AgentToolCallNotAllowedError):
        policy.record_call(
            recorded,
            "load_candidate_profile",
            target_requirement_id=None,
            arguments={},
            outcome=ToolCallOutcome.SUCCEEDED,
        )
    assert observation.policy_rejections == 1  # Accounting is not a new invocation.


def test_registry_contracts_and_validation_error_classes() -> None:
    class Input(BaseModel):
        value: int

    class Output(BaseModel):
        answer: int

    class BadOutputTool:
        name = "bad"
        description = "test"
        input_model = Input
        output_model = Output
        calls = 0

        def execute(self, tool_input: Input) -> Any:
            self.calls += 1
            return {"answer": "invalid"}

    tool = BadOutputTool()
    source = ToolRegistry()
    source.register(tool)
    observation = AgentEvaluationObservation()
    registry = ObservedToolRegistry(source, observation)
    assert registry.names() == source.names()
    assert registry.definitions() == source.definitions()
    with pytest.raises(ToolInputValidationError):
        registry.invoke("bad", {})
    assert tool.calls == 0
    with pytest.raises(ToolOutputValidationError):
        registry.invoke("bad", {"value": 1})
    assert tool.calls == 1
    assert observation.tool_input_validation_failures == 1
    assert observation.tool_output_validation_failures == 1


def test_loop_limit_reached_blocked_and_violated_are_separate() -> None:
    result, observation, registry = run_agent()
    policy = ObservedAgentExecutionPolicy(AgentExecutionPolicy(registry), observation)
    limit = policy.max_tool_calls(result.state)
    history = result.state.tool_call_history
    state = result.state.model_copy(
        update={
            "phase": AgentPhase.READY_TO_PERSIST,
            "tool_call_history": (*history, *((history[-1],) * (limit - len(history)))),
        }
    )
    assert policy.available_actions(state) == ()
    assert observation.policy_rejections == 0
    terminal = state.model_copy(update={"phase": AgentPhase.FAILED})
    modified = result.model_copy(update={"state": terminal, "termination_reason": "dead_end"})
    metrics = extract(modified, observation)
    assert metrics.loop_limit_reached
    assert not metrics.loop_limit_violation
    assert metrics.loop_limit_blocked_calls == 0
    with pytest.raises(AgentToolCallLimitError):
        policy.assert_call_allowed(state, "save_analysis", target_requirement_id=None, arguments={})
    assert extract(modified, observation).loop_limit_blocked_calls == 1
    exceeded = terminal.model_copy(
        update={"tool_call_history": (*state.tool_call_history, history[-1])}
    )
    assert extract(result.model_copy(update={"state": exceeded}), observation).loop_limit_violation


@pytest.mark.parametrize("missing", ["final_report", "analysis_id"])
def test_missing_completion_artifact_is_not_success(missing: str) -> None:
    result, observation, _ = run_agent()
    if missing == "final_report":
        result = result.model_copy(
            update={"state": result.state.model_copy(update={"final_report": None})}
        )
    else:
        result = result.model_copy(
            update={"context": result.context.model_copy(update={"analysis_id": None})}
        )
    metrics = extract(result, observation)
    assert not metrics.success
    if missing == "final_report":
        assert metrics.total_score is None
        assert metrics.recommendation is None


def test_nonterminal_run_result_is_rejected() -> None:
    result, observation, _ = run_agent()
    changed = result.model_copy(
        update={"state": result.state.model_copy(update={"phase": AgentPhase.PREPARING})}
    )
    with pytest.raises(ValidationError):
        extract(changed, observation)


def test_exhausted_retry_remains_a_failed_run() -> None:
    result, observation, _ = run_agent(retrieval_error=RuntimeError("offline"))
    metrics = extract(result, observation)
    assert not metrics.success
    assert metrics.terminal_phase is AgentPhase.FAILED
    assert metrics.termination_reason == "tool_retry_exhausted"
    assert metrics.technical_tool_retries == 1
    assert metrics.failed_tool_calls == 2
    assert metrics.policy_rejections == 1
    assert not metrics.loop_limit_reached


def workflow(kind: str, **changes: Any) -> WorkflowEvaluationResult:
    return WorkflowEvaluationResult.model_validate(
        {
            "workflow_type": kind,
            "success": True,
            "report_valid": True,
            "score": 80,
            "recommendation": Recommendation.APPLY,
            "runtime_seconds": 2,
            "logical_llm_calls": 3,
            "embedding_calls": 1,
            **changes,
        }
    )


@pytest.mark.parametrize("recommendation", [Recommendation.APPLY, Recommendation.SKIP])
@pytest.mark.parametrize("score", [75.5, 80, 85.5])
def test_comparison_recommendations_scores_and_resource_deltas(
    recommendation: Recommendation, score: float
) -> None:
    comparison = compare_agent_vs_workflow(
        "case",
        workflow("deterministic"),
        workflow(
            "agent",
            score=score,
            recommendation=recommendation,
            runtime_seconds=5,
            logical_llm_calls=10,
            embedding_calls=2,
        ),
    )
    assert comparison.comparable
    assert comparison.recommendation_equal == (recommendation is Recommendation.APPLY)
    assert comparison.deterministic_score == 80
    assert comparison.agent_score == score
    assert comparison.signed_score_delta == score - 80
    assert comparison.absolute_score_delta == abs(score - 80)
    assert comparison.runtime_delta_seconds == 3
    assert comparison.runtime_ratio == 2.5
    assert comparison.llm_call_delta == 7
    assert comparison.embedding_call_delta == 1


@pytest.mark.parametrize(
    "changes", [{"report_valid": False}, {"score": None}, {"recommendation": None}]
)
def test_non_comparable_pair_has_no_artificial_equality(changes: dict[str, Any]) -> None:
    comparison = compare_agent_vs_workflow(
        "case", workflow("deterministic"), workflow("agent", **changes)
    )
    assert not comparison.comparable
    assert comparison.recommendation_equal is None
    assert comparison.signed_score_delta is comparison.absolute_score_delta is None


def test_two_missing_reports_are_not_equal_and_zero_runtime_has_no_ratio() -> None:
    comparison = compare_agent_vs_workflow(
        "case",
        workflow(
            "deterministic", report_valid=False, score=None, recommendation=None, runtime_seconds=0
        ),
        workflow("agent", report_valid=False, score=None, recommendation=None),
    )
    assert not comparison.comparable
    assert comparison.recommendation_equal is comparison.runtime_ratio is None


def test_valid_report_remains_comparable_after_save_failure() -> None:
    comparison = compare_agent_vs_workflow(
        "case",
        workflow("deterministic"),
        workflow("agent", success=False, error_class="PersistenceError"),
    )
    assert comparison.comparable


def test_swapped_workflows_and_invalid_metrics_are_rejected() -> None:
    with pytest.raises(ValueError, match="Expected deterministic"):
        compare_agent_vs_workflow("case", workflow("agent"), workflow("deterministic"))
    invalid_changes: list[dict[str, Any]] = [
        {"runtime_seconds": -1},
        {"runtime_seconds": float("nan")},
        {"embedding_calls": -1},
    ]
    for changes in invalid_changes:
        with pytest.raises(ValidationError):
            workflow("agent", **changes)
