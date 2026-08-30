from typing import Any

import pytest
from pydantic import BaseModel

from application_agent.application import AgentExecutionPolicy, argument_fingerprint
from application_agent.domain.enums import (
    AgentPhase,
    RequirementCategory,
    RequirementObligation,
    RequirementProgressStatus,
    ToolCallOutcome,
)
from application_agent.domain.models import (
    AgentActionCandidate,
    AgentState,
    JobRequirement,
    RequirementProgress,
)
from application_agent.errors import (
    AgentToolCallLimitError,
    AgentToolCallNotAllowedError,
)
from application_agent.tools import ToolRegistry

TOOL_NAMES = (
    "load_candidate_profile",
    "parse_job_advertisement",
    "search_candidate_evidence",
    "match_requirement",
    "validate_claims",
    "calculate_fit_score",
    "save_analysis",
    "request_human_review",
)


class ToolInput(BaseModel):
    value: str = "test"


class ToolOutput(BaseModel):
    done: bool = True


class StubTool:
    description = "Policy test tool"
    input_model = ToolInput
    output_model = ToolOutput

    def __init__(self, name: str) -> None:
        self.name = name

    def execute(self, tool_input: ToolInput) -> ToolOutput:
        return ToolOutput(done=bool(tool_input.value))


@pytest.fixture
def policy() -> AgentExecutionPolicy:
    registry = ToolRegistry()
    for name in TOOL_NAMES:
        registry.register(StubTool(name))
    return AgentExecutionPolicy(registry)


def requirement(requirement_id: str) -> JobRequirement:
    return JobRequirement(
        requirement_id=requirement_id,
        description="Python",
        normalized_name="python",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="Python",
    )


def state_with_progress(
    status: RequirementProgressStatus,
    *,
    requirement_ids: tuple[str, ...] = ("req-1",),
    phase: AgentPhase = AgentPhase.ANALYZING_REQUIREMENTS,
) -> AgentState:
    return AgentState(
        job_id="job-1",
        phase=phase,
        parsed_requirements=[requirement(item) for item in requirement_ids],
        requirement_progress=[
            RequirementProgress(requirement_id=item, status=status) for item in requirement_ids
        ],
    )


def record(
    policy: AgentExecutionPolicy,
    state: AgentState,
    tool_name: str,
    outcome: ToolCallOutcome,
    *,
    target: str | None = None,
    arguments: dict[str, Any] | None = None,
) -> AgentState:
    return policy.record_call(
        state,
        tool_name,
        target_requirement_id=target,
        arguments=arguments or {"value": "test"},
        outcome=outcome,
    )


def test_unknown_tool_is_rejected(policy: AgentExecutionPolicy) -> None:
    with pytest.raises(AgentToolCallNotAllowedError, match="allowlist"):
        policy.assert_call_allowed(
            AgentState(job_id="job-1", phase=AgentPhase.PREPARING),
            "unknown",
            target_requirement_id=None,
            arguments={},
        )


def test_tool_in_wrong_phase_is_rejected(policy: AgentExecutionPolicy) -> None:
    with pytest.raises(AgentToolCallNotAllowedError, match="phase"):
        policy.assert_call_allowed(
            AgentState(job_id="job-1"),
            "load_candidate_profile",
            target_requirement_id=None,
            arguments={},
        )


def test_search_for_unknown_requirement_is_rejected(policy: AgentExecutionPolicy) -> None:
    with pytest.raises(AgentToolCallNotAllowedError, match="unknown"):
        policy.assert_call_allowed(
            state_with_progress(RequirementProgressStatus.PENDING),
            "search_candidate_evidence",
            target_requirement_id="missing",
            arguments={},
        )


@pytest.mark.parametrize(
    ("tool_name", "allowed_status"),
    [
        ("search_candidate_evidence", RequirementProgressStatus.PENDING),
        ("match_requirement", RequirementProgressStatus.EVIDENCE_RETRIEVED),
        ("validate_claims", RequirementProgressStatus.MATCHED),
        ("request_human_review", RequirementProgressStatus.REVIEW_REQUIRED),
    ],
)
def test_requirement_tool_requires_exact_progress(
    policy: AgentExecutionPolicy,
    tool_name: str,
    allowed_status: RequirementProgressStatus,
) -> None:
    state = state_with_progress(allowed_status)
    assert policy.assert_call_allowed(
        state,
        tool_name,
        target_requirement_id="req-1",
        arguments={},
    )

    wrong_status = (
        RequirementProgressStatus.MATCHED
        if allowed_status is not RequirementProgressStatus.MATCHED
        else RequirementProgressStatus.PENDING
    )
    with pytest.raises(AgentToolCallNotAllowedError, match="progress"):
        policy.assert_call_allowed(
            state_with_progress(wrong_status),
            tool_name,
            target_requirement_id="req-1",
            arguments={},
        )


@pytest.mark.parametrize(
    ("tool_name", "phase"),
    [
        ("calculate_fit_score", AgentPhase.READY_FOR_SCORING),
        ("save_analysis", AgentPhase.READY_TO_PERSIST),
    ],
)
def test_late_global_tools_require_exact_phase(
    policy: AgentExecutionPolicy,
    tool_name: str,
    phase: AgentPhase,
) -> None:
    state = state_with_progress(RequirementProgressStatus.VALIDATED, phase=phase)
    assert policy.assert_call_allowed(state, tool_name, target_requirement_id=None, arguments={})

    with pytest.raises(AgentToolCallNotAllowedError, match="phase"):
        policy.assert_call_allowed(
            state.model_copy(update={"phase": AgentPhase.PREPARING}),
            tool_name,
            target_requirement_id=None,
            arguments={},
        )


@pytest.mark.parametrize(
    "phase",
    [
        AgentPhase.COMPLETED,
        AgentPhase.COMPLETED_WITH_REVIEW,
        AgentPhase.REJECTED,
        AgentPhase.FAILED,
    ],
)
def test_terminal_state_rejects_calls(policy: AgentExecutionPolicy, phase: AgentPhase) -> None:
    with pytest.raises(AgentToolCallNotAllowedError, match="Terminal"):
        policy.assert_call_allowed(
            AgentState(job_id="job-1", phase=phase),
            "load_candidate_profile",
            target_requirement_id=None,
            arguments={},
        )


def test_first_call_and_one_retry_after_failure_are_allowed(
    policy: AgentExecutionPolicy,
) -> None:
    state = AgentState(job_id="job-1", phase=AgentPhase.PREPARING)
    state = record(policy, state, "load_candidate_profile", ToolCallOutcome.FAILED)

    assert policy.assert_call_allowed(
        state,
        "load_candidate_profile",
        target_requirement_id=None,
        arguments={"value": "retry"},
    )


def test_second_retry_is_rejected(policy: AgentExecutionPolicy) -> None:
    state = AgentState(job_id="job-1", phase=AgentPhase.PREPARING)
    state = record(policy, state, "load_candidate_profile", ToolCallOutcome.FAILED)
    state = record(
        policy,
        state,
        "load_candidate_profile",
        ToolCallOutcome.FAILED,
        arguments={"value": "retry"},
    )

    with pytest.raises(AgentToolCallNotAllowedError, match="retry limit"):
        policy.assert_call_allowed(
            state,
            "load_candidate_profile",
            target_requirement_id=None,
            arguments={},
        )


def test_repeat_after_success_is_rejected(policy: AgentExecutionPolicy) -> None:
    state = record(
        policy,
        AgentState(job_id="job-1", phase=AgentPhase.PREPARING),
        "parse_job_advertisement",
        ToolCallOutcome.SUCCEEDED,
    )

    with pytest.raises(AgentToolCallNotAllowedError, match="Successful"):
        policy.assert_call_allowed(
            state,
            "parse_job_advertisement",
            target_requirement_id=None,
            arguments={},
        )


def test_same_tool_for_different_requirements_is_not_a_repeat(
    policy: AgentExecutionPolicy,
) -> None:
    state = state_with_progress(
        RequirementProgressStatus.PENDING,
        requirement_ids=("req-1", "req-2"),
    )
    state = record(
        policy,
        state,
        "search_candidate_evidence",
        ToolCallOutcome.SUCCEEDED,
        target="req-1",
    )

    assert policy.assert_call_allowed(
        state,
        "search_candidate_evidence",
        target_requirement_id="req-2",
        arguments={},
    )
    assert state.repeated_tool_calls == {}


def test_fingerprint_is_canonical_and_distinguishes_arguments() -> None:
    first = argument_fingerprint({"outer": {"b": 2, "a": 1}, "items": [1, 2]})
    reordered = argument_fingerprint({"items": [1, 2], "outer": {"a": 1, "b": 2}})

    assert first == reordered
    assert first != argument_fingerprint({"outer": {"a": 2, "b": 1}, "items": [1, 2]})


def test_history_stores_fingerprint_but_not_payload(policy: AgentExecutionPolicy) -> None:
    secret = "TOP-SECRET candidate payload"
    state = record(
        policy,
        AgentState(job_id="job-1", phase=AgentPhase.PREPARING),
        "load_candidate_profile",
        ToolCallOutcome.FAILED,
        arguments={"value": secret},
    )

    serialized = state.model_dump_json()
    assert secret not in serialized
    assert state.tool_call_history[0].argument_fingerprint == argument_fingerprint(
        {"value": secret}
    )


def test_repeated_calls_and_derived_counters_stay_consistent(
    policy: AgentExecutionPolicy,
) -> None:
    state = AgentState(job_id="job-1", phase=AgentPhase.PREPARING)
    state = record(policy, state, "load_candidate_profile", ToolCallOutcome.FAILED)
    state = record(policy, state, "parse_job_advertisement", ToolCallOutcome.SUCCEEDED)
    state = record(policy, state, "load_candidate_profile", ToolCallOutcome.SUCCEEDED)

    assert state.tool_call_count == len(state.tool_call_history) == 3
    assert state.repeated_tool_calls == {"load_candidate_profile:<global>": 1}


def test_dynamic_limit_uses_exact_requirement_count(policy: AgentExecutionPolicy) -> None:
    assert policy.max_tool_calls(AgentState(job_id="job-1")) == 8
    assert (
        policy.max_tool_calls(
            state_with_progress(
                RequirementProgressStatus.PENDING,
                requirement_ids=("req-1", "req-2", "req-3"),
            )
        )
        == 29
    )


def test_dynamic_total_limit_is_enforced(policy: AgentExecutionPolicy) -> None:
    state = AgentState(job_id="job-1", phase=AgentPhase.PREPARING)
    history: list[dict[str, object]] = []
    for index in range(policy.max_tool_calls(state)):
        history.append(
            {
                "tool_name": "load_candidate_profile",
                "argument_fingerprint": f"fingerprint-{index}",
                "outcome": ToolCallOutcome.FAILED,
            }
        )
    state = AgentState.model_validate({**state.model_dump(), "tool_call_history": history})

    with pytest.raises(AgentToolCallLimitError, match="limit"):
        policy.assert_call_allowed(
            state,
            "load_candidate_profile",
            target_requirement_id=None,
            arguments={},
        )


def test_preparing_actions_exclude_success_and_keep_failed_retry(
    policy: AgentExecutionPolicy,
) -> None:
    state = AgentState(job_id="job-1", phase=AgentPhase.PREPARING)
    assert [item.tool_name for item in policy.available_actions(state)] == [
        "load_candidate_profile",
        "parse_job_advertisement",
    ]

    state = record(policy, state, "load_candidate_profile", ToolCallOutcome.SUCCEEDED)
    assert [item.tool_name for item in policy.available_actions(state)] == [
        "parse_job_advertisement"
    ]

    retry_state = record(
        policy,
        AgentState(job_id="job-1", phase=AgentPhase.PREPARING),
        "load_candidate_profile",
        ToolCallOutcome.FAILED,
    )
    assert "load_candidate_profile" in {
        item.tool_name for item in policy.available_actions(retry_state)
    }


@pytest.mark.parametrize(
    ("status", "expected_tool"),
    [
        (RequirementProgressStatus.PENDING, "search_candidate_evidence"),
        (RequirementProgressStatus.EVIDENCE_RETRIEVED, "match_requirement"),
        (RequirementProgressStatus.MATCHED, "validate_claims"),
        (RequirementProgressStatus.REVIEW_REQUIRED, "request_human_review"),
        (RequirementProgressStatus.VALIDATED, None),
        (RequirementProgressStatus.REJECTED, None),
    ],
)
def test_requirement_progress_resolves_expected_action(
    policy: AgentExecutionPolicy,
    status: RequirementProgressStatus,
    expected_tool: str | None,
) -> None:
    actions = policy.available_actions(state_with_progress(status))

    assert [item.tool_name for item in actions] == (
        [expected_tool] if expected_tool is not None else []
    )


@pytest.mark.parametrize(
    ("phase", "expected_tool"),
    [
        (AgentPhase.READY_FOR_SCORING, "calculate_fit_score"),
        (AgentPhase.READY_TO_PERSIST, "save_analysis"),
        (AgentPhase.INITIALIZED, None),
        (AgentPhase.SCORED, None),
        (AgentPhase.COMPLETED, None),
        (AgentPhase.COMPLETED_WITH_REVIEW, None),
        (AgentPhase.REJECTED, None),
        (AgentPhase.FAILED, None),
    ],
)
def test_phase_resolves_expected_global_or_no_action(
    policy: AgentExecutionPolicy,
    phase: AgentPhase,
    expected_tool: str | None,
) -> None:
    state = AgentState(job_id="job-1", phase=phase)
    actions = policy.available_actions(state)

    assert [item.tool_name for item in actions] == (
        [expected_tool] if expected_tool is not None else []
    )


def test_multiple_requirement_actions_follow_state_order(
    policy: AgentExecutionPolicy,
) -> None:
    requirements = [requirement("req-2"), requirement("req-1")]
    state = AgentState(
        job_id="job-1",
        phase=AgentPhase.ANALYZING_REQUIREMENTS,
        parsed_requirements=requirements,
        requirement_progress=[
            RequirementProgress(
                requirement_id="req-2",
                status=RequirementProgressStatus.MATCHED,
            ),
            RequirementProgress(
                requirement_id="req-1",
                status=RequirementProgressStatus.PENDING,
            ),
        ],
    )

    assert policy.available_actions(state) == (
        AgentActionCandidate(tool_name="validate_claims", target_requirement_id="req-2"),
        AgentActionCandidate(tool_name="search_candidate_evidence", target_requirement_id="req-1"),
    )
