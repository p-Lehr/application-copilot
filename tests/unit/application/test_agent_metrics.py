from typing import Any, cast

import pytest
from prometheus_client import CollectorRegistry, generate_latest

from application_agent.domain.enums import AgentPhase, ClaimValidationResult
from application_agent.metrics import AgentMetrics

from .test_agent_orchestrator import setup_orchestrator
from .test_agent_run import FirstActionPlanner


def metric_text(registry: CollectorRegistry) -> str:
    return generate_latest(registry).decode("utf-8")


@pytest.mark.parametrize(
    ("validation", "expected_phase", "status"),
    [
        (ClaimValidationResult.APPROVED, AgentPhase.COMPLETED, "completed"),
        (
            ClaimValidationResult.HUMAN_REVIEW_REQUIRED,
            AgentPhase.COMPLETED_WITH_REVIEW,
            "completed_with_review",
        ),
        (ClaimValidationResult.REJECTED, AgentPhase.REJECTED, "rejected"),
    ],
)
def test_terminal_run_status_and_duration_are_recorded_once(
    validation: ClaimValidationResult,
    expected_phase: AgentPhase,
    status: str,
) -> None:
    registry = CollectorRegistry()
    metrics = AgentMetrics(registry)
    orchestrator, *_ = setup_orchestrator(
        cast(Any, FirstActionPlanner()), validation=validation, metrics=metrics
    )

    result = orchestrator.run(job_id="job-1", profile_id="profile-1", job_text="private")
    rendered = metric_text(registry)

    assert result.state.phase is expected_phase
    assert f'application_agent_runs_total{{status="{status}"}} 1.0' in rendered
    assert f'application_agent_run_duration_seconds_count{{status="{status}"}} 1.0' in rendered


def test_failed_retry_counts_actual_attempts_but_not_policy_rejection() -> None:
    registry = CollectorRegistry()
    metrics = AgentMetrics(registry)
    orchestrator, *_ = setup_orchestrator(
        cast(Any, FirstActionPlanner()),
        retrieval_error=RuntimeError("private"),
        retrieval_failures=-1,
        metrics=metrics,
    )

    result = orchestrator.run(job_id="job-1", profile_id="profile-1", job_text="private")
    rendered = metric_text(registry)

    assert result.state.phase is AgentPhase.FAILED
    assert 'application_agent_runs_total{status="failed"} 1.0' in rendered
    assert (
        'application_agent_tool_calls_total{status="failed",tool="search_candidate_evidence"} 2.0'
        in rendered
    )
    assert (
        'application_agent_tool_calls_total{status="succeeded",tool="load_candidate_profile"} 1.0'
        in rendered
    )
    assert "policy_rejected" not in rendered


def test_planner_failure_does_not_create_tool_metric() -> None:
    class FailingPlanner(FirstActionPlanner):
        def plan_next_action(self, *args: Any, **kwargs: Any) -> Any:
            from application_agent.errors import AgentPlannerDecisionError

            del args, kwargs
            raise AgentPlannerDecisionError("private")

    registry = CollectorRegistry()
    metrics = AgentMetrics(registry)
    orchestrator, *_ = setup_orchestrator(cast(Any, FailingPlanner()), metrics=metrics)

    orchestrator.run(job_id="job-1", profile_id="profile-1", job_text="private")
    rendered = metric_text(registry)

    assert 'application_agent_runs_total{status="failed"} 1.0' in rendered
    assert "application_agent_tool_calls_total{" not in rendered
    assert 'application_agent_run_duration_seconds_count{status="failed"} 1.0' in rendered
