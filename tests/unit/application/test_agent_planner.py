import pytest
from pydantic import ValidationError

from application_agent.adapters.llm.fake_provider import FakeLLMProvider
from application_agent.application import AgentPlannerDecision, LLMAgentPlanner
from application_agent.domain.enums import (
    AgentPhase,
    RequirementCategory,
    RequirementObligation,
    RequirementProgressStatus,
    ToolCallOutcome,
    VerificationStatus,
)
from application_agent.domain.models import (
    AgentActionCandidate,
    AgentState,
    JobRequirement,
    RequirementMatch,
    RequirementProgress,
    ToolCallRecord,
)
from application_agent.errors import (
    AgentNoAvailableActionError,
    AgentPlannerDecisionError,
)
from application_agent.prompts.agent_planning import PROMPT_VERSION


def requirement(requirement_id: str, normalized_name: str) -> JobRequirement:
    return JobRequirement(
        requirement_id=requirement_id,
        description="SAFE-DESCRIPTION",
        normalized_name=normalized_name,
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="FULL-JOB-TEXT-MUST-STAY-HIDDEN",
    )


def planner_state() -> AgentState:
    requirements = [
        requirement("real-requirement-id-1", "python"),
        requirement("real-requirement-id-2", "kubernetes"),
    ]
    return AgentState(
        job_id="job-1",
        phase=AgentPhase.ANALYZING_REQUIREMENTS,
        parsed_requirements=requirements,
        requirement_progress=[
            RequirementProgress(
                requirement_id=item.requirement_id,
                status=RequirementProgressStatus.PENDING,
            )
            for item in requirements
        ],
        matches=[
            RequirementMatch(
                requirement_id="real-requirement-id-1",
                status=VerificationStatus.VERIFIED,
                evidence_ids=["SECRET-EVIDENCE-ID"],
                confidence=0.9,
                explanation="SECRET-EVIDENCE-PAYLOAD",
            )
        ],
        tool_call_history=(
            ToolCallRecord(
                tool_name="load_candidate_profile",
                argument_fingerprint="SECRET-FINGERPRINT",
                outcome=ToolCallOutcome.SUCCEEDED,
            ),
        ),
    )


def actions() -> tuple[AgentActionCandidate, ...]:
    return (
        AgentActionCandidate(
            tool_name="search_candidate_evidence",
            target_requirement_id="real-requirement-id-1",
        ),
        AgentActionCandidate(
            tool_name="search_candidate_evidence",
            target_requirement_id="real-requirement-id-2",
        ),
    )


def test_planner_uses_provider_and_resolves_local_reference() -> None:
    provider = FakeLLMProvider({"action_ref": "action_2"})

    selected = LLMAgentPlanner(provider).plan_next_action(planner_state(), actions())

    assert provider.call_count == 1
    assert selected == actions()[1]
    assert selected.target_requirement_id == "real-requirement-id-2"


def test_unknown_local_reference_is_rejected_without_fallback() -> None:
    provider = FakeLLMProvider({"action_ref": "action_99"})

    with pytest.raises(AgentPlannerDecisionError, match="unknown local"):
        LLMAgentPlanner(provider).plan_next_action(planner_state(), actions())


def test_no_actions_skips_provider_call() -> None:
    provider = FakeLLMProvider({"action_ref": "action_1"})

    with pytest.raises(AgentNoAvailableActionError):
        LLMAgentPlanner(provider).plan_next_action(planner_state(), ())

    assert provider.call_count == 0


def test_multiple_actions_use_local_refs_without_real_requirement_ids() -> None:
    provider = FakeLLMProvider({"action_ref": "action_1"})

    LLMAgentPlanner(provider).plan_next_action(planner_state(), actions())

    assert '"action_ref": "action_1"' in provider.last_user_prompt
    assert '"action_ref": "action_2"' in provider.last_user_prompt
    assert "real-requirement-id-1" not in provider.last_user_prompt
    assert "real-requirement-id-2" not in provider.last_user_prompt


def test_prompt_contains_only_safe_requirement_and_action_metadata() -> None:
    provider = FakeLLMProvider({"action_ref": "action_1"})

    LLMAgentPlanner(provider).plan_next_action(planner_state(), actions())

    prompt = provider.last_system_prompt + provider.last_user_prompt
    assert "python" in prompt
    assert "MUST" in prompt
    assert "FULL-JOB-TEXT-MUST-STAY-HIDDEN" not in prompt
    assert "SECRET-EVIDENCE-ID" not in prompt
    assert "SECRET-EVIDENCE-PAYLOAD" not in prompt
    assert "SECRET-FINGERPRINT" not in prompt
    assert "CandidateProfile" not in prompt


def test_prompt_forbids_free_arguments_and_uses_versioned_prompt() -> None:
    provider = FakeLLMProvider({"action_ref": "action_1"})

    LLMAgentPlanner(provider).plan_next_action(planner_state(), actions())

    assert "Erzeuge keine Tool-Argumente" in provider.last_system_prompt
    assert PROMPT_VERSION == "agent-planning-v1"
    assert PROMPT_VERSION in provider.last_user_prompt


def test_planner_output_schema_contains_only_action_ref() -> None:
    assert set(AgentPlannerDecision.model_fields) == {"action_ref"}

    with pytest.raises(ValidationError):
        AgentPlannerDecision.model_validate({"action_ref": "action_1", "reasoning": "not allowed"})


def test_duplicate_action_candidates_are_rejected_before_provider_call() -> None:
    provider = FakeLLMProvider({"action_ref": "action_1"})
    duplicate = actions()[0]

    with pytest.raises(AgentPlannerDecisionError, match="unique"):
        LLMAgentPlanner(provider).plan_next_action(planner_state(), (duplicate, duplicate))

    assert provider.call_count == 0


def test_fake_provider_rejects_free_tool_name_instead_of_action_ref() -> None:
    provider = FakeLLMProvider({"tool_name": "search_candidate_evidence"})

    with pytest.raises(AgentPlannerDecisionError, match="could not be validated"):
        LLMAgentPlanner(provider).plan_next_action(planner_state(), actions())
