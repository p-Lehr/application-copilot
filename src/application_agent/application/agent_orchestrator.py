"""Single-step orchestration across planner, policy, registry, and state machine."""

from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field

from application_agent.application.agent_execution_policy import AgentExecutionPolicy
from application_agent.application.agent_state_machine import AgentStateMachine
from application_agent.application.analysis_finalizer import AnalysisFinalizer
from application_agent.domain.enums import (
    AgentPhase,
    ClaimValidationResult,
    RequirementProgressStatus,
    ToolCallOutcome,
)
from application_agent.domain.models import (
    AgentActionCandidate,
    AgentState,
    CandidateProfile,
    ClaimValidation,
    EvidenceCandidate,
    FitScore,
    HumanReviewRequest,
    JobAdvertisement,
    JobRequirement,
    RequirementMatch,
)
from application_agent.domain.models.types import NonEmptyStr
from application_agent.errors import (
    AgentNoAvailableActionError,
    AgentOrchestrationError,
    AgentPlannerDecisionError,
    AgentToolCallNotAllowedError,
    LLMProviderError,
)
from application_agent.evidence_matcher import MAX_EVIDENCE_CANDIDATES
from application_agent.metrics import AGENT_METRICS, AgentMetrics
from application_agent.observability import get_logger
from application_agent.ports import AgentPlanner
from application_agent.tools import (
    CalculateFitScoreInput,
    CalculateFitScoreOutput,
    LoadCandidateProfileInput,
    LoadCandidateProfileOutput,
    MatchRequirementInput,
    MatchRequirementOutput,
    ParseJobAdvertisementInput,
    ParseJobAdvertisementOutput,
    RequestHumanReviewInput,
    RequestHumanReviewOutput,
    SaveAnalysisInput,
    SaveAnalysisOutput,
    SearchCandidateEvidenceInput,
    SearchCandidateEvidenceOutput,
    ToolRegistry,
    ValidateClaimsInput,
    ValidateClaimsOutput,
)

logger = get_logger(__name__)

_TERMINAL_PHASES = frozenset(
    {
        AgentPhase.COMPLETED,
        AgentPhase.COMPLETED_WITH_REVIEW,
        AgentPhase.REJECTED,
        AgentPhase.FAILED,
    }
)


class AgentRunContext(BaseModel):
    """Typed working artifacts that are never passed wholesale to the planner."""

    model_config = ConfigDict(frozen=True)

    profile_id: NonEmptyStr
    job_text: NonEmptyStr
    candidate_profile: CandidateProfile | None = None
    job_advertisement: JobAdvertisement | None = None
    evidence_candidates: dict[NonEmptyStr, tuple[EvidenceCandidate, ...]] = Field(
        default_factory=dict
    )
    claim_validations: dict[NonEmptyStr, ClaimValidation] = Field(default_factory=dict)
    fit_score: FitScore | None = None
    human_review_requests: tuple[HumanReviewRequest, ...] = Field(default_factory=tuple)
    analysis_id: NonEmptyStr | None = None


class AgentStepResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    state: AgentState
    context: AgentRunContext
    executed_action: AgentActionCandidate | None = None


class AgentRunResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    state: AgentState
    context: AgentRunContext
    termination_reason: NonEmptyStr


class AgentStepExecutionError(AgentOrchestrationError):
    """Expose the failed-call history while preserving the original exception chain."""

    def __init__(
        self,
        state: AgentState,
        context: AgentRunContext,
        action: AgentActionCandidate,
    ) -> None:
        super().__init__("Agent tool execution failed")
        self.state = state
        self.context = context
        self.action = action


class AgentStepProcessingError(AgentOrchestrationError):
    """Expose state after a successful call whose output could not be applied."""

    def __init__(self, state: AgentState, context: AgentRunContext) -> None:
        super().__init__("Agent tool output could not be applied")
        self.state = state
        self.context = context


class AgentOrchestrator:
    """Execute exactly one planner-selected and policy-authorized tool action."""

    def __init__(
        self,
        *,
        planner: AgentPlanner,
        execution_policy: AgentExecutionPolicy,
        state_machine: AgentStateMachine,
        registry: ToolRegistry,
        analysis_finalizer: AnalysisFinalizer,
        retrieval_top_k: int = 10,
        max_consecutive_planner_failures: int = 2,
        metrics: AgentMetrics = AGENT_METRICS,
    ) -> None:
        self._planner = planner
        self._execution_policy = execution_policy
        self._state_machine = state_machine
        self._registry = registry
        self._analysis_finalizer = analysis_finalizer
        self._retrieval_top_k = retrieval_top_k
        self._max_consecutive_planner_failures = max_consecutive_planner_failures
        self._metrics = metrics

    def start(self, *, job_id: str, profile_id: str, job_text: str) -> AgentStepResult:
        state = self._state_machine.initialize(job_id)
        state = self._state_machine.transition(state, AgentPhase.PREPARING)
        context = AgentRunContext(profile_id=profile_id, job_text=job_text)
        return AgentStepResult(state=state, context=context)

    def step(self, *, state: AgentState, context: AgentRunContext) -> AgentStepResult:
        actions = self._execution_policy.available_actions(state)
        action = self._planner.plan_next_action(state, actions)
        return self._execute_action(state=state, context=context, action=action)

    def run(self, *, job_id: str, profile_id: str, job_text: str) -> AgentRunResult:
        started_at = perf_counter()
        started = self.start(job_id=job_id, profile_id=profile_id, job_text=job_text)
        state, context = started.state, started.context
        consecutive_planner_failures = 0
        logger.info(
            "agent.run.started",
            agent_phase=state.phase.value,
            requirement_count=0,
        )

        while state.phase not in _TERMINAL_PHASES:
            if not self._execution_policy.available_actions(state):
                return self._failed_run(
                    state,
                    context,
                    started_at,
                    reason="dead_end",
                    error_class=AgentNoAvailableActionError.__name__,
                )
            try:
                result = self.step(state=state, context=context)
            except AgentStepExecutionError as error:
                state, context = error.state, error.context
                retry_result = self._retry_action(
                    state=state,
                    context=context,
                    action=error.action,
                    started_at=started_at,
                )
                if isinstance(retry_result, AgentRunResult):
                    return retry_result
                state, context = retry_result.state, retry_result.context
                consecutive_planner_failures = 0
                continue
            except AgentStepProcessingError as error:
                return self._failed_run(
                    error.state,
                    error.context,
                    started_at,
                    reason="processing_failure",
                    error_class=AgentStepProcessingError.__name__,
                )
            except (AgentPlannerDecisionError, LLMProviderError) as error:
                consecutive_planner_failures += 1
                logger.warning(
                    "agent.planner.failed",
                    agent_phase=state.phase.value,
                    failure_count=consecutive_planner_failures,
                    error_class=type(error).__name__,
                )
                if consecutive_planner_failures >= self._max_consecutive_planner_failures:
                    return self._failed_run(
                        state,
                        context,
                        started_at,
                        reason="planner_failure_limit",
                        error_class=type(error).__name__,
                    )
                continue
            except AgentToolCallNotAllowedError as error:
                return self._failed_run(
                    state,
                    context,
                    started_at,
                    reason="policy_rejected",
                    error_class=type(error).__name__,
                )
            except AgentOrchestrationError as error:
                return self._failed_run(
                    state,
                    context,
                    started_at,
                    reason="orchestration_failure",
                    error_class=type(error).__name__,
                )
            state, context = result.state, result.context
            consecutive_planner_failures = 0

        return self._terminal_result(state, context, started_at)

    def _execute_action(
        self,
        *,
        state: AgentState,
        context: AgentRunContext,
        action: AgentActionCandidate,
    ) -> AgentStepResult:
        tool_input = self._build_tool_input(state, context, action)

        self._execution_policy.assert_call_allowed(
            state,
            action.tool_name,
            target_requirement_id=action.target_requirement_id,
            arguments=tool_input,
        )
        attempt_number = 1 + sum(
            record.tool_name == action.tool_name
            and record.target_requirement_id == action.target_requirement_id
            for record in state.tool_call_history
        )
        logger.info(
            "agent.tool.started",
            agent_phase=state.phase.value,
            tool_name=action.tool_name,
            attempt_number=attempt_number,
            tool_call_count=state.tool_call_count,
        )
        try:
            output = self._registry.invoke(action.tool_name, tool_input.model_dump(mode="python"))
        except Exception as error:
            self._metrics.record_tool_call(tool=action.tool_name, status="failed")
            failed_state = self._execution_policy.record_call(
                state,
                action.tool_name,
                target_requirement_id=action.target_requirement_id,
                arguments=tool_input,
                outcome=ToolCallOutcome.FAILED,
            )
            logger.error(
                "agent.tool.failed",
                agent_phase=state.phase.value,
                tool_name=action.tool_name,
                attempt_number=attempt_number,
                tool_call_count=failed_state.tool_call_count,
                error_class=type(error).__name__,
            )
            raise AgentStepExecutionError(failed_state, context, action) from error

        self._metrics.record_tool_call(tool=action.tool_name, status="succeeded")
        succeeded_state = self._execution_policy.record_call(
            state,
            action.tool_name,
            target_requirement_id=action.target_requirement_id,
            arguments=tool_input,
            outcome=ToolCallOutcome.SUCCEEDED,
        )
        try:
            next_state, next_context = self._apply_output(succeeded_state, context, action, output)
        except Exception as error:
            raise AgentStepProcessingError(succeeded_state, context) from error
        logger.info(
            "agent.tool.succeeded",
            agent_phase=next_state.phase.value,
            tool_name=action.tool_name,
            attempt_number=attempt_number,
            tool_call_count=next_state.tool_call_count,
        )
        return AgentStepResult(
            state=next_state,
            context=next_context,
            executed_action=action,
        )

    def _retry_action(
        self,
        *,
        state: AgentState,
        context: AgentRunContext,
        action: AgentActionCandidate,
        started_at: float,
    ) -> AgentStepResult | AgentRunResult:
        while True:
            try:
                tool_input = self._build_tool_input(state, context, action)
                self._execution_policy.assert_call_allowed(
                    state,
                    action.tool_name,
                    target_requirement_id=action.target_requirement_id,
                    arguments=tool_input,
                )
            except (AgentOrchestrationError, AgentToolCallNotAllowedError) as error:
                return self._failed_run(
                    state,
                    context,
                    started_at,
                    reason="tool_retry_exhausted",
                    error_class=type(error).__name__,
                )
            logger.info(
                "agent.tool.retry",
                agent_phase=state.phase.value,
                tool_name=action.tool_name,
                tool_call_count=state.tool_call_count,
            )
            try:
                return self._execute_action(
                    state=state,
                    context=context,
                    action=action,
                )
            except AgentStepExecutionError as error:
                state, context = error.state, error.context
                continue
            except AgentStepProcessingError as error:
                return self._failed_run(
                    error.state,
                    error.context,
                    started_at,
                    reason="processing_failure",
                    error_class=type(error).__name__,
                )

    def _failed_run(
        self,
        state: AgentState,
        context: AgentRunContext,
        started_at: float,
        *,
        reason: str,
        error_class: str,
    ) -> AgentRunResult:
        if state.phase not in _TERMINAL_PHASES:
            state = self._state_machine.transition(state, AgentPhase.FAILED)
        duration_seconds = perf_counter() - started_at
        self._metrics.record_run(status="failed", duration_seconds=duration_seconds)
        logger.error(
            "agent.run.failed",
            agent_phase=state.phase.value,
            tool_call_count=state.tool_call_count,
            requirement_count=len(state.parsed_requirements),
            duration_ms=round(duration_seconds * 1000, 3),
            termination_reason=reason,
            error_class=error_class,
        )
        return AgentRunResult(
            state=state,
            context=context,
            termination_reason=reason,
        )

    def _terminal_result(
        self,
        state: AgentState,
        context: AgentRunContext,
        started_at: float,
    ) -> AgentRunResult:
        status = state.phase.value.lower()
        event = (
            "agent.run.rejected" if state.phase is AgentPhase.REJECTED else "agent.run.completed"
        )
        duration_seconds = perf_counter() - started_at
        self._metrics.record_run(status=status, duration_seconds=duration_seconds)
        logger.info(
            event,
            agent_phase=state.phase.value,
            tool_call_count=state.tool_call_count,
            requirement_count=len(state.parsed_requirements),
            duration_ms=round(duration_seconds * 1000, 3),
        )
        return AgentRunResult(
            state=state,
            context=context,
            termination_reason=status,
        )

    def _build_tool_input(
        self,
        state: AgentState,
        context: AgentRunContext,
        action: AgentActionCandidate,
    ) -> BaseModel:
        requirement = self._target_requirement(state, action)
        profile = context.candidate_profile
        match = self._target_match(state, action)

        if action.tool_name == "load_candidate_profile":
            return LoadCandidateProfileInput(profile_id=context.profile_id)
        if action.tool_name == "parse_job_advertisement":
            return ParseJobAdvertisementInput(job_id=state.job_id, job_text=context.job_text)
        if action.tool_name == "search_candidate_evidence":
            return SearchCandidateEvidenceInput(
                requirement=self._require(requirement, "requirement"),
                profile=self._require(profile, "candidate profile"),
                top_k=self._retrieval_top_k,
            )
        if action.tool_name == "match_requirement":
            requirement_id = self._require(action.target_requirement_id, "requirement ID")
            candidates = context.evidence_candidates.get(requirement_id)
            if candidates is None:
                raise AgentOrchestrationError("Required evidence candidates are missing")
            return MatchRequirementInput(
                requirement=self._require(requirement, "requirement"),
                candidates=list(candidates[:MAX_EVIDENCE_CANDIDATES]),
                profile=self._require(profile, "candidate profile"),
            )
        if action.tool_name == "validate_claims":
            return ValidateClaimsInput(
                requirement_match=self._require(match, "requirement match"),
                candidate_profile=self._require(profile, "candidate profile"),
            )
        if action.tool_name == "request_human_review":
            requirement_id = self._require(action.target_requirement_id, "requirement ID")
            validation = context.claim_validations.get(requirement_id)
            if (
                validation is None
                or validation.result is not ClaimValidationResult.HUMAN_REVIEW_REQUIRED
            ):
                raise AgentOrchestrationError("Required review validation is missing")
            reason = ("; ".join(validation.reasons) or "Human review is required")[:500]
            return RequestHumanReviewInput(
                requirement_id=requirement_id,
                category=self._require(requirement, "requirement").category,
                reason=reason,
            )
        if action.tool_name == "calculate_fit_score":
            return CalculateFitScoreInput(
                requirements=list(state.parsed_requirements),
                matches=list(state.matches),
            )
        if action.tool_name == "save_analysis":
            return SaveAnalysisInput(
                candidate_profile=self._require(profile, "candidate profile"),
                report=self._require(state.final_report, "final report"),
            )
        raise AgentOrchestrationError("Selected agent action is unsupported")

    def _apply_output(
        self,
        state: AgentState,
        context: AgentRunContext,
        action: AgentActionCandidate,
        output: BaseModel,
    ) -> tuple[AgentState, AgentRunContext]:
        target = action.target_requirement_id
        if isinstance(output, LoadCandidateProfileOutput):
            context = context.model_copy(update={"candidate_profile": output.candidate_profile})
            return self._finish_preparation(state, context), context
        if isinstance(output, ParseJobAdvertisementOutput):
            context = context.model_copy(update={"job_advertisement": output.job_advertisement})
            state = self._state_machine.set_requirements(
                state, output.job_advertisement.parsed_requirements
            )
            return self._finish_preparation(state, context), context
        if isinstance(output, SearchCandidateEvidenceOutput):
            requirement_id = self._require(target, "requirement ID")
            evidence = dict(context.evidence_candidates)
            evidence[requirement_id] = tuple(output.candidates)
            context = context.model_copy(update={"evidence_candidates": evidence})
            state = self._state_machine.advance_requirement(
                state, requirement_id, RequirementProgressStatus.EVIDENCE_RETRIEVED
            )
            return state, context
        if isinstance(output, MatchRequirementOutput):
            requirement_id = self._require(target, "requirement ID")
            state = state.model_copy(
                update={"matches": self._upsert_match(state, output.requirement_match)}
            )
            state = self._state_machine.advance_requirement(
                state, requirement_id, RequirementProgressStatus.MATCHED
            )
            return state, context
        if isinstance(output, ValidateClaimsOutput):
            return self._apply_validation(state, context, output.claim_validation)
        if isinstance(output, RequestHumanReviewOutput):
            context = context.model_copy(
                update={
                    "human_review_requests": (
                        *context.human_review_requests,
                        output.review_request,
                    )
                }
            )
            return self._maybe_ready_for_scoring(state, context), context
        if isinstance(output, CalculateFitScoreOutput):
            context = context.model_copy(update={"fit_score": output.fit_score})
            state = self._state_machine.transition(state, AgentPhase.SCORED)
            state = self._finalize(state, context)
            state = self._state_machine.transition(state, AgentPhase.READY_TO_PERSIST)
            return state, context
        if isinstance(output, SaveAnalysisOutput):
            context = context.model_copy(update={"analysis_id": output.analysis_id})
            target_phase = (
                AgentPhase.COMPLETED_WITH_REVIEW
                if context.human_review_requests
                else AgentPhase.COMPLETED
            )
            state = self._state_machine.transition(state, target_phase)
            return state, context
        raise AgentOrchestrationError("Tool returned an unsupported output type")

    def _apply_validation(
        self,
        state: AgentState,
        context: AgentRunContext,
        validation: ClaimValidation,
    ) -> tuple[AgentState, AgentRunContext]:
        validations = dict(context.claim_validations)
        validations[validation.requirement_id] = validation
        context = context.model_copy(update={"claim_validations": validations})
        if validation.result is ClaimValidationResult.APPROVED:
            target = RequirementProgressStatus.VALIDATED
        elif validation.result is ClaimValidationResult.HUMAN_REVIEW_REQUIRED:
            target = RequirementProgressStatus.REVIEW_REQUIRED
            match = self._require(
                next(
                    (
                        item
                        for item in state.matches
                        if item.requirement_id == validation.requirement_id
                    ),
                    None,
                ),
                "requirement match",
            )
            reviewed = match.model_copy(update={"human_review_required": True})
            state = state.model_copy(update={"matches": self._upsert_match(state, reviewed)})
            state = state.model_copy(
                update={
                    "unresolved_items": [
                        *state.unresolved_items,
                        validation.requirement_id,
                    ]
                }
            )
        else:
            target = RequirementProgressStatus.REJECTED

        state = self._state_machine.advance_requirement(state, validation.requirement_id, target)
        if target is RequirementProgressStatus.REJECTED:
            return self._state_machine.transition(state, AgentPhase.REJECTED), context
        return self._maybe_ready_for_scoring(state, context), context

    def _finish_preparation(self, state: AgentState, context: AgentRunContext) -> AgentState:
        if context.candidate_profile is not None and context.job_advertisement is not None:
            return self._state_machine.transition(state, AgentPhase.ANALYZING_REQUIREMENTS)
        return state

    def _maybe_ready_for_scoring(self, state: AgentState, context: AgentRunContext) -> AgentState:
        completed = {
            RequirementProgressStatus.VALIDATED,
            RequirementProgressStatus.REVIEW_REQUIRED,
        }
        if not state.requirement_progress or any(
            item.status not in completed for item in state.requirement_progress
        ):
            return state
        requested = {item.requirement_id for item in context.human_review_requests}
        if any(
            item.status is RequirementProgressStatus.REVIEW_REQUIRED
            and item.requirement_id not in requested
            for item in state.requirement_progress
        ):
            return state
        return self._state_machine.transition(state, AgentPhase.READY_FOR_SCORING)

    def _finalize(self, state: AgentState, context: AgentRunContext) -> AgentState:
        report = self._analysis_finalizer.finalize(
            job=self._require(context.job_advertisement, "job advertisement"),
            profile=self._require(context.candidate_profile, "candidate profile"),
            matches=list(state.matches),
            claim_validations=list(context.claim_validations.values()),
            fit_score=self._require(context.fit_score, "fit score"),
        )
        return state.model_copy(update={"final_report": report})

    @staticmethod
    def _target_requirement(
        state: AgentState, action: AgentActionCandidate
    ) -> JobRequirement | None:
        return next(
            (
                item
                for item in state.parsed_requirements
                if item.requirement_id == action.target_requirement_id
            ),
            None,
        )

    @staticmethod
    def _target_match(state: AgentState, action: AgentActionCandidate) -> RequirementMatch | None:
        return next(
            (item for item in state.matches if item.requirement_id == action.target_requirement_id),
            None,
        )

    @staticmethod
    def _upsert_match(
        state: AgentState, requirement_match: RequirementMatch
    ) -> list[RequirementMatch]:
        return [
            *(
                item
                for item in state.matches
                if item.requirement_id != requirement_match.requirement_id
            ),
            requirement_match,
        ]

    @staticmethod
    def _require[ValueT](value: ValueT | None, artifact: str) -> ValueT:
        if value is None:
            raise AgentOrchestrationError(f"Required {artifact} is missing")
        return value
