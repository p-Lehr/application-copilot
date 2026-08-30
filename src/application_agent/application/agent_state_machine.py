"""Deterministic, Python-controlled transitions for an agent run."""

from application_agent.domain.enums import AgentPhase, RequirementProgressStatus
from application_agent.domain.models import AgentState, JobRequirement, RequirementProgress
from application_agent.errors import AgentStateTransitionError

_TERMINAL_PHASES = frozenset(
    {
        AgentPhase.COMPLETED,
        AgentPhase.COMPLETED_WITH_REVIEW,
        AgentPhase.REJECTED,
        AgentPhase.FAILED,
    }
)

_NORMAL_TRANSITIONS = {
    AgentPhase.INITIALIZED: AgentPhase.PREPARING,
    AgentPhase.PREPARING: AgentPhase.ANALYZING_REQUIREMENTS,
    AgentPhase.ANALYZING_REQUIREMENTS: AgentPhase.READY_FOR_SCORING,
    AgentPhase.READY_FOR_SCORING: AgentPhase.SCORED,
    AgentPhase.SCORED: AgentPhase.READY_TO_PERSIST,
}

_PROGRESS_TRANSITIONS = {
    RequirementProgressStatus.PENDING: frozenset({RequirementProgressStatus.EVIDENCE_RETRIEVED}),
    RequirementProgressStatus.EVIDENCE_RETRIEVED: frozenset({RequirementProgressStatus.MATCHED}),
    RequirementProgressStatus.MATCHED: frozenset(
        {
            RequirementProgressStatus.VALIDATED,
            RequirementProgressStatus.REVIEW_REQUIRED,
            RequirementProgressStatus.REJECTED,
        }
    ),
}


class AgentStateMachine:
    """Owns all allowed phase and requirement-progress transitions."""

    def initialize(self, job_id: str) -> AgentState:
        return AgentState(job_id=job_id)

    def transition(self, state: AgentState, target: AgentPhase) -> AgentState:
        if state.phase in _TERMINAL_PHASES:
            raise AgentStateTransitionError("Terminal agent state cannot be changed")

        if target in {AgentPhase.FAILED, AgentPhase.REJECTED}:
            return state.model_copy(update={"phase": target})

        if state.phase is AgentPhase.READY_TO_PERSIST:
            self._validate_completion_target(state, target)
            return state.model_copy(update={"phase": target})

        if _NORMAL_TRANSITIONS.get(state.phase) is not target:
            raise AgentStateTransitionError("Agent phase transition is not allowed")

        if target is AgentPhase.READY_FOR_SCORING:
            self._validate_ready_for_scoring(state)

        return state.model_copy(update={"phase": target})

    def set_requirements(self, state: AgentState, requirements: list[JobRequirement]) -> AgentState:
        if state.phase is not AgentPhase.PREPARING:
            raise AgentStateTransitionError("Requirements cannot be set in this agent phase")

        requirement_ids = [item.requirement_id for item in requirements]
        if len(requirement_ids) != len(set(requirement_ids)):
            raise AgentStateTransitionError("Parsed requirements contain duplicate references")
        progress = [RequirementProgress(requirement_id=item) for item in requirement_ids]
        return state.model_copy(
            update={
                "parsed_requirements": list(requirements),
                "requirement_progress": progress,
            }
        )

    def advance_requirement(
        self,
        state: AgentState,
        requirement_id: str,
        target: RequirementProgressStatus,
    ) -> AgentState:
        if state.phase is not AgentPhase.ANALYZING_REQUIREMENTS:
            raise AgentStateTransitionError(
                "Requirement progress cannot be changed in this agent phase"
            )
        matches = [
            item for item in state.requirement_progress if item.requirement_id == requirement_id
        ]
        if len(matches) != 1:
            raise AgentStateTransitionError(
                "Requirement progress reference is unknown or ambiguous"
            )
        current = matches[0]
        if target not in _PROGRESS_TRANSITIONS.get(current.status, frozenset()):
            raise AgentStateTransitionError("Requirement progress transition is not allowed")
        updated = [
            item.model_copy(update={"status": target})
            if item.requirement_id == requirement_id
            else item
            for item in state.requirement_progress
        ]
        return state.model_copy(update={"requirement_progress": updated})

    @staticmethod
    def _validate_ready_for_scoring(state: AgentState) -> None:
        statuses = {item.status for item in state.requirement_progress}
        if RequirementProgressStatus.REJECTED in statuses:
            raise AgentStateTransitionError("Rejected requirements cannot proceed to scoring")
        completed = {
            RequirementProgressStatus.VALIDATED,
            RequirementProgressStatus.REVIEW_REQUIRED,
        }
        if not state.requirement_progress or not statuses <= completed:
            raise AgentStateTransitionError("Requirements are not ready for scoring")

    @staticmethod
    def _validate_completion_target(state: AgentState, target: AgentPhase) -> None:
        has_review = any(
            item.status is RequirementProgressStatus.REVIEW_REQUIRED
            for item in state.requirement_progress
        )
        expected = AgentPhase.COMPLETED_WITH_REVIEW if has_review else AgentPhase.COMPLETED
        if target is not expected:
            raise AgentStateTransitionError("Final agent phase does not match review state")
