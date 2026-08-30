"""LLM-assisted selection constrained to Python-generated local action references."""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, ValidationError

from application_agent.domain.models import AgentActionCandidate, AgentState
from application_agent.domain.models.types import NonEmptyStr
from application_agent.errors import (
    AgentNoAvailableActionError,
    AgentPlannerDecisionError,
    InvalidStructuredOutputError,
)
from application_agent.ports import LLMProvider
from application_agent.prompts.agent_planning import (
    AGENT_PLANNING_SYSTEM_PROMPT,
    PlannerPromptAction,
    build_agent_planning_user_prompt,
)


class AgentPlannerDecision(BaseModel):
    """Minimal structured output accepted from the planner model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action_ref: NonEmptyStr


class LLMAgentPlanner:
    def __init__(self, llm_provider: LLMProvider) -> None:
        self._llm_provider = llm_provider

    def plan_next_action(
        self,
        state: AgentState,
        actions: Sequence[AgentActionCandidate],
    ) -> AgentActionCandidate:
        if not actions:
            raise AgentNoAvailableActionError("No action is available for planning")

        identities = [(action.tool_name, action.target_requirement_id) for action in actions]
        if len(identities) != len(set(identities)):
            raise AgentPlannerDecisionError("Planner action candidates must be unique")

        action_by_ref = {f"action_{index}": action for index, action in enumerate(actions, start=1)}
        prompt_actions = self._build_prompt_actions(state, action_by_ref)
        try:
            decision = self._llm_provider.generate_structured(
                system_prompt=AGENT_PLANNING_SYSTEM_PROMPT,
                user_prompt=build_agent_planning_user_prompt(state.phase, prompt_actions),
                output_schema=AgentPlannerDecision,
            )
        except (InvalidStructuredOutputError, ValidationError) as error:
            raise AgentPlannerDecisionError("Planner output could not be validated") from error

        try:
            return action_by_ref[decision.action_ref]
        except KeyError as error:
            raise AgentPlannerDecisionError(
                "Planner selected an unknown local action reference"
            ) from error

    @staticmethod
    def _build_prompt_actions(
        state: AgentState,
        action_by_ref: dict[str, AgentActionCandidate],
    ) -> list[PlannerPromptAction]:
        requirements = {
            requirement.requirement_id: requirement for requirement in state.parsed_requirements
        }
        prompt_actions: list[PlannerPromptAction] = []
        for action_ref, action in action_by_ref.items():
            requirement = (
                requirements.get(action.target_requirement_id)
                if action.target_requirement_id is not None
                else None
            )
            prompt_actions.append(
                PlannerPromptAction(
                    action_ref=action_ref,
                    tool_name=action.tool_name,
                    requirement_category=(
                        requirement.category if requirement is not None else None
                    ),
                    requirement_obligation=(
                        requirement.obligation if requirement is not None else None
                    ),
                    requirement_importance=(
                        requirement.importance if requirement is not None else None
                    ),
                    requirement_normalized_name=(
                        requirement.normalized_name if requirement is not None else None
                    ),
                )
            )
        return prompt_actions
