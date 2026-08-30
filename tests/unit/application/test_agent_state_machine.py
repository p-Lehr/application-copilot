import pytest
from pydantic import ValidationError

from application_agent.application import AgentStateMachine
from application_agent.domain.enums import (
    AgentPhase,
    RequirementCategory,
    RequirementObligation,
    RequirementProgressStatus,
)
from application_agent.domain.models import AgentState, JobRequirement, RequirementProgress
from application_agent.errors import AgentStateTransitionError


def requirement(requirement_id: str = "requirement-1") -> JobRequirement:
    return JobRequirement(
        requirement_id=requirement_id,
        description="Python experience",
        normalized_name="python",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="Python experience",
    )


def analyzing_state(
    machine: AgentStateMachine,
    requirements: list[JobRequirement] | None = None,
) -> AgentState:
    state = machine.transition(machine.initialize("job-1"), AgentPhase.PREPARING)
    state = machine.set_requirements(state, requirements or [requirement()])
    return machine.transition(state, AgentPhase.ANALYZING_REQUIREMENTS)


def advance_to(
    machine: AgentStateMachine,
    state: AgentState,
    target: RequirementProgressStatus,
) -> AgentState:
    sequence = [
        RequirementProgressStatus.EVIDENCE_RETRIEVED,
        RequirementProgressStatus.MATCHED,
        target,
    ]
    for status in sequence:
        state = machine.advance_requirement(state, "requirement-1", status)
    return state


def ready_to_persist_state(
    machine: AgentStateMachine,
    final_progress: RequirementProgressStatus,
) -> AgentState:
    state = advance_to(machine, analyzing_state(machine), final_progress)
    state = machine.transition(state, AgentPhase.READY_FOR_SCORING)
    state = machine.transition(state, AgentPhase.SCORED)
    return machine.transition(state, AgentPhase.READY_TO_PERSIST)


def test_initial_state_is_typed_and_empty() -> None:
    state = AgentStateMachine().initialize("job-1")

    assert state.phase is AgentPhase.INITIALIZED
    assert state.requirement_progress == []
    assert state.tool_call_count == 0


def test_allows_normal_transition() -> None:
    machine = AgentStateMachine()

    state = machine.transition(machine.initialize("job-1"), AgentPhase.PREPARING)

    assert state.phase is AgentPhase.PREPARING


def test_rejects_skipped_phase() -> None:
    machine = AgentStateMachine()

    with pytest.raises(AgentStateTransitionError):
        machine.transition(machine.initialize("job-1"), AgentPhase.READY_FOR_SCORING)


def test_completed_is_terminal() -> None:
    machine = AgentStateMachine()
    state = machine.transition(
        ready_to_persist_state(machine, RequirementProgressStatus.VALIDATED),
        AgentPhase.COMPLETED,
    )

    assert state.phase is AgentPhase.COMPLETED
    with pytest.raises(AgentStateTransitionError):
        machine.transition(state, AgentPhase.FAILED)


def test_review_requires_completed_with_review_and_is_terminal() -> None:
    machine = AgentStateMachine()
    ready = ready_to_persist_state(machine, RequirementProgressStatus.REVIEW_REQUIRED)

    with pytest.raises(AgentStateTransitionError):
        machine.transition(ready, AgentPhase.COMPLETED)
    completed = machine.transition(ready, AgentPhase.COMPLETED_WITH_REVIEW)

    assert completed.phase is AgentPhase.COMPLETED_WITH_REVIEW
    with pytest.raises(AgentStateTransitionError):
        machine.transition(completed, AgentPhase.FAILED)


def test_rejected_is_terminal_and_cannot_reach_scoring() -> None:
    machine = AgentStateMachine()
    state = machine.transition(analyzing_state(machine), AgentPhase.REJECTED)

    assert state.phase is AgentPhase.REJECTED
    with pytest.raises(AgentStateTransitionError):
        machine.transition(state, AgentPhase.READY_FOR_SCORING)


def test_failed_is_terminal() -> None:
    machine = AgentStateMachine()
    state = machine.transition(machine.initialize("job-1"), AgentPhase.FAILED)

    assert state.phase is AgentPhase.FAILED
    with pytest.raises(AgentStateTransitionError):
        machine.transition(state, AgentPhase.PREPARING)


def test_ready_for_scoring_requires_every_requirement_to_be_finished() -> None:
    machine = AgentStateMachine()
    state = analyzing_state(machine, [requirement(), requirement("requirement-2")])
    state = advance_to(machine, state, RequirementProgressStatus.VALIDATED)

    with pytest.raises(AgentStateTransitionError):
        machine.transition(state, AgentPhase.READY_FOR_SCORING)


def test_review_required_counts_as_finished_for_scoring() -> None:
    machine = AgentStateMachine()
    state = advance_to(
        machine,
        analyzing_state(machine),
        RequirementProgressStatus.REVIEW_REQUIRED,
    )

    state = machine.transition(state, AgentPhase.READY_FOR_SCORING)

    assert state.phase is AgentPhase.READY_FOR_SCORING


def test_review_required_does_not_stop_processing_other_requirements() -> None:
    machine = AgentStateMachine()
    state = analyzing_state(machine, [requirement(), requirement("requirement-2")])
    state = advance_to(machine, state, RequirementProgressStatus.REVIEW_REQUIRED)
    for status in (
        RequirementProgressStatus.EVIDENCE_RETRIEVED,
        RequirementProgressStatus.MATCHED,
        RequirementProgressStatus.VALIDATED,
    ):
        state = machine.advance_requirement(state, "requirement-2", status)

    state = machine.transition(state, AgentPhase.READY_FOR_SCORING)

    assert state.phase is AgentPhase.READY_FOR_SCORING


def test_rejected_requirement_prevents_scoring() -> None:
    machine = AgentStateMachine()
    state = advance_to(
        machine,
        analyzing_state(machine),
        RequirementProgressStatus.REJECTED,
    )

    with pytest.raises(AgentStateTransitionError):
        machine.transition(state, AgentPhase.READY_FOR_SCORING)


def test_unknown_requirement_progress_reference_is_rejected() -> None:
    machine = AgentStateMachine()
    state = analyzing_state(machine)

    with pytest.raises(AgentStateTransitionError):
        machine.advance_requirement(
            state,
            "unknown",
            RequirementProgressStatus.EVIDENCE_RETRIEVED,
        )


def test_duplicate_requirement_progress_reference_is_rejected() -> None:
    item = RequirementProgress(requirement_id="requirement-1")

    with pytest.raises(ValidationError):
        AgentState(
            job_id="job-1",
            parsed_requirements=[requirement()],
            requirement_progress=[item, item],
        )


def test_duplicate_parsed_requirement_reference_is_rejected() -> None:
    machine = AgentStateMachine()
    state = machine.transition(machine.initialize("job-1"), AgentPhase.PREPARING)

    with pytest.raises(AgentStateTransitionError):
        machine.set_requirements(state, [requirement(), requirement()])
