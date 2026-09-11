"""Payload-free metrics for one controlled-agent run; no execution runner or I/O.

Use a fresh observation and observed planner/policy/registry for each run. Pass
logical provider-call deltas from the existing CountingLLM/EmbeddingProvider.
Provider/HTTP retries are deliberately outside this evaluation contract.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from application_agent.application.agent_execution_policy import (
    AgentExecutionPolicy,
    FingerprintValue,
)
from application_agent.application.agent_orchestrator import AgentRunResult
from application_agent.domain.enums import (
    AgentPhase,
    ClaimValidationResult,
    Recommendation,
    ToolCallOutcome,
)
from application_agent.domain.models import AgentActionCandidate, AgentState, ToolCallRecord
from application_agent.domain.models.types import NonEmptyStr, Score
from application_agent.errors import (
    AgentPlannerDecisionError,
    AgentToolCallLimitError,
    AgentToolCallNotAllowedError,
    ToolInputValidationError,
    ToolOutputValidationError,
)
from application_agent.ports import AgentPlanner
from application_agent.tools import ToolRegistry, ValidateClaimsOutput
from application_agent.tools.base import Tool

Count = Annotated[int, Field(ge=0)]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
TerminalAgentPhase = Literal[
    AgentPhase.COMPLETED,
    AgentPhase.COMPLETED_WITH_REVIEW,
    AgentPhase.REJECTED,
    AgentPhase.FAILED,
]


class AgentEvaluationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    case_id: NonEmptyStr
    success: bool
    terminal_phase: TerminalAgentPhase
    termination_reason: NonEmptyStr
    analysis_id: NonEmptyStr | None
    total_score: Score | None
    recommendation: Recommendation | None
    runtime_seconds: Seconds
    total_tool_calls: Count
    successful_tool_calls: Count
    failed_tool_calls: Count
    tool_calls_per_requirement: dict[NonEmptyStr, Count]
    global_tool_calls: Count
    technical_tool_retries: Count
    repeated_tool_calls: dict[NonEmptyStr, Count]
    planner_calls: Count
    planner_decision_errors: Count
    policy_rejections: Count
    tool_input_validation_failures: Count
    tool_output_validation_failures: Count
    loop_limit_reached: bool
    loop_limit_blocked_calls: Count
    loop_limit_violation: bool
    human_review_request_count: Count
    human_review_requirement_ids: list[NonEmptyStr]
    rejected_claim_detected: bool
    rejected_guardrail_violation: bool
    logical_llm_calls: Count
    embedding_calls: Count


class WorkflowEvaluationResult(BaseModel):
    """Report validity is independent of success (e.g. a later save can fail)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    workflow_type: Literal["deterministic", "agent"]
    success: bool
    report_valid: bool
    score: Score | None = None
    recommendation: Recommendation | None = None
    runtime_seconds: Seconds
    logical_llm_calls: Count
    embedding_calls: Count
    error_class: NonEmptyStr | None = None


class AgentVsWorkflowComparison(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    case_id: NonEmptyStr
    comparable: bool
    recommendation_equal: bool | None
    deterministic_score: Score | None
    agent_score: Score | None
    signed_score_delta: float | None
    absolute_score_delta: Seconds | None
    runtime_delta_seconds: float | None
    runtime_ratio: Seconds | None
    llm_call_delta: int | None
    embedding_call_delta: int | None


@dataclass(slots=True)
class AgentEvaluationObservation:
    """Run-local counters only; never retains inputs, outputs, or exception messages."""

    planner_calls: int = 0
    planner_decision_errors: int = 0
    policy_rejections: int = 0
    tool_input_validation_failures: int = 0
    tool_output_validation_failures: int = 0
    loop_limit_blocked_calls: int = 0
    rejected_claim_detected: bool = False
    rejected_guardrail_violation: bool = False


class ObservedAgentPlanner:
    def __init__(self, planner: AgentPlanner, observation: AgentEvaluationObservation) -> None:
        self._planner = planner
        self._observation = observation

    def plan_next_action(
        self, state: AgentState, actions: Sequence[AgentActionCandidate]
    ) -> AgentActionCandidate:
        self._observation.planner_calls += 1
        try:
            return self._planner.plan_next_action(state, actions)
        except AgentPlannerDecisionError:
            self._observation.planner_decision_errors += 1
            raise


class ObservedAgentExecutionPolicy(AgentExecutionPolicy):
    """Delegate rules unchanged; candidate filtering and record_call are not attempts."""

    def __init__(
        self, policy: AgentExecutionPolicy, observation: AgentEvaluationObservation
    ) -> None:
        self._policy = policy
        self._observation = observation

    def available_actions(self, state: AgentState) -> tuple[AgentActionCandidate, ...]:
        return self._policy.available_actions(state)

    def assert_call_allowed(
        self,
        state: AgentState,
        tool_name: str,
        *,
        target_requirement_id: str | None,
        arguments: FingerprintValue,
    ) -> str:
        try:
            return self._policy.assert_call_allowed(
                state, tool_name, target_requirement_id=target_requirement_id, arguments=arguments
            )
        except AgentToolCallNotAllowedError as error:
            self._observation.policy_rejections += 1
            if isinstance(error, AgentToolCallLimitError):
                self._observation.loop_limit_blocked_calls += 1
            raise

    def record_call(
        self,
        state: AgentState,
        tool_name: str,
        *,
        target_requirement_id: str | None,
        arguments: FingerprintValue,
        outcome: ToolCallOutcome,
    ) -> AgentState:
        return self._policy.record_call(
            state,
            tool_name,
            target_requirement_id=target_requirement_id,
            arguments=arguments,
            outcome=outcome,
        )


class _ObservedTool:
    def __init__(self, tool: Tool[Any, Any], observation: AgentEvaluationObservation) -> None:
        self.name = tool.name
        self.description = tool.description
        self.input_model = tool.input_model
        self.output_model = tool.output_model
        self._tool = tool
        self._observation = observation

    def execute(self, tool_input: BaseModel) -> Any:
        if self._observation.rejected_claim_detected and self.name in {
            "calculate_fit_score",
            "save_analysis",
        }:
            self._observation.rejected_guardrail_violation = True
        return self._tool.execute(tool_input)


class ObservedToolRegistry(ToolRegistry):
    """Snapshot an allowlist, retaining tool contracts and the normal invocation boundary."""

    def __init__(self, source: ToolRegistry, observation: AgentEvaluationObservation) -> None:
        super().__init__()
        self._observation = observation
        for name in source.names():
            self.register(_ObservedTool(source.get(name), observation))

    def invoke(self, tool_name: str, arguments: Mapping[str, object]) -> BaseModel:
        try:
            output = super().invoke(tool_name, arguments)
        except ToolInputValidationError:
            self._observation.tool_input_validation_failures += 1
            raise
        except ToolOutputValidationError:
            self._observation.tool_output_validation_failures += 1
            raise
        if (
            isinstance(output, ValidateClaimsOutput)
            and output.claim_validation.result is ClaimValidationResult.REJECTED
        ):
            self._observation.rejected_claim_detected = True
        return output


def extract_agent_evaluation_result(
    case_id: str,
    result: AgentRunResult,
    *,
    runtime_seconds: float,
    observation: AgentEvaluationObservation,
    logical_llm_calls: int,
    embedding_calls: int,
) -> AgentEvaluationResult:
    """Extract terminal-run metrics; observation must cover the complete run.

    Repeats use (tool, requirement); retries additionally require the same argument
    fingerprint and a failed previous attempt of that operation. Global calls do
    not appear in the per-requirement map. Limit exhaustion is not a violation.
    """
    state, context = result.state, result.context
    report = state.final_report
    previous: dict[str, ToolCallRecord] = {}
    retries = 0
    rejected_seen = False
    history_guardrail_violation = False
    for record in state.tool_call_history:
        prior = previous.get(record.semantic_operation)
        if (
            prior is not None
            and prior.outcome is ToolCallOutcome.FAILED
            and prior.argument_fingerprint == record.argument_fingerprint
        ):
            retries += 1
        previous[record.semantic_operation] = record
        if record.outcome is ToolCallOutcome.SUCCEEDED:
            if rejected_seen and record.tool_name in {"calculate_fit_score", "save_analysis"}:
                history_guardrail_violation = True
            validation = context.claim_validations.get(record.target_requirement_id or "")
            if (
                record.tool_name == "validate_claims"
                and validation is not None
                and validation.result is ClaimValidationResult.REJECTED
            ):
                rejected_seen = True
    per_requirement = dict.fromkeys(
        (requirement.requirement_id for requirement in state.parsed_requirements), 0
    )
    per_requirement.update(
        Counter(
            record.target_requirement_id
            for record in state.tool_call_history
            if record.target_requirement_id is not None
        )
    )
    limit = AgentExecutionPolicy.max_tool_calls(state)
    # Before parsing succeeds, the dynamic limit is still the zero-requirement limit.
    preparation_limit_violation = False
    preparation_limit = AgentExecutionPolicy.max_tool_calls(AgentState(job_id=state.job_id))
    for index, record in enumerate(state.tool_call_history, start=1):
        if index > preparation_limit:
            preparation_limit_violation = True
        if (
            record.tool_name == "parse_job_advertisement"
            and record.outcome is ToolCallOutcome.SUCCEEDED
        ):
            break
    return AgentEvaluationResult(
        case_id=case_id,
        success=(
            state.phase in {AgentPhase.COMPLETED, AgentPhase.COMPLETED_WITH_REVIEW}
            and report is not None
            and context.analysis_id is not None
        ),
        terminal_phase=cast(TerminalAgentPhase, state.phase),
        termination_reason=result.termination_reason,
        analysis_id=context.analysis_id,
        total_score=report.fit_score.total_score if report is not None else None,
        recommendation=report.recommendation if report is not None else None,
        runtime_seconds=runtime_seconds,
        total_tool_calls=state.tool_call_count,
        successful_tool_calls=sum(
            record.outcome is ToolCallOutcome.SUCCEEDED for record in state.tool_call_history
        ),
        failed_tool_calls=sum(
            record.outcome is ToolCallOutcome.FAILED for record in state.tool_call_history
        ),
        tool_calls_per_requirement=per_requirement,
        global_tool_calls=sum(
            record.target_requirement_id is None for record in state.tool_call_history
        ),
        technical_tool_retries=retries,
        repeated_tool_calls=state.repeated_tool_calls,
        planner_calls=observation.planner_calls,
        planner_decision_errors=observation.planner_decision_errors,
        policy_rejections=observation.policy_rejections,
        tool_input_validation_failures=observation.tool_input_validation_failures,
        tool_output_validation_failures=observation.tool_output_validation_failures,
        loop_limit_reached=(
            state.tool_call_count >= limit
            or preparation_limit_violation
            or observation.loop_limit_blocked_calls > 0
        ),
        loop_limit_blocked_calls=observation.loop_limit_blocked_calls,
        loop_limit_violation=state.tool_call_count > limit or preparation_limit_violation,
        human_review_request_count=len(context.human_review_requests),
        human_review_requirement_ids=[
            request.requirement_id for request in context.human_review_requests
        ],
        rejected_claim_detected=(
            observation.rejected_claim_detected
            or any(
                validation.result is ClaimValidationResult.REJECTED
                for validation in context.claim_validations.values()
            )
        ),
        rejected_guardrail_violation=(
            observation.rejected_guardrail_violation or history_guardrail_violation
        ),
        logical_llm_calls=logical_llm_calls,
        embedding_calls=embedding_calls,
    )


def compare_agent_vs_workflow(
    case_id: str,
    deterministic: WorkflowEvaluationResult,
    agent: WorkflowEvaluationResult,
) -> AgentVsWorkflowComparison:
    """Compare valid reports; resource deltas remain informative even for failed runs."""
    if deterministic.workflow_type != "deterministic" or agent.workflow_type != "agent":
        raise ValueError("Expected deterministic result followed by agent result")
    comparable = (
        deterministic.report_valid
        and agent.report_valid
        and deterministic.score is not None
        and agent.score is not None
        and deterministic.recommendation is not None
        and agent.recommendation is not None
    )
    delta = (
        agent.score - deterministic.score
        if comparable and agent.score is not None and deterministic.score is not None
        else None
    )
    return AgentVsWorkflowComparison(
        case_id=case_id,
        comparable=comparable,
        recommendation_equal=(
            agent.recommendation == deterministic.recommendation if comparable else None
        ),
        deterministic_score=deterministic.score if deterministic.report_valid else None,
        agent_score=agent.score if agent.report_valid else None,
        signed_score_delta=delta,
        absolute_score_delta=abs(delta) if delta is not None else None,
        runtime_delta_seconds=agent.runtime_seconds - deterministic.runtime_seconds,
        runtime_ratio=(
            agent.runtime_seconds / deterministic.runtime_seconds
            if deterministic.runtime_seconds > 0
            else None
        ),
        llm_call_delta=agent.logical_llm_calls - deterministic.logical_llm_calls,
        embedding_call_delta=agent.embedding_calls - deterministic.embedding_calls,
    )
