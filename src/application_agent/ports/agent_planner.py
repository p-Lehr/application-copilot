"""Port for selecting one Python-authorized next agent action."""

from collections.abc import Sequence
from typing import Protocol

from application_agent.domain.models import AgentActionCandidate, AgentState


class AgentPlanner(Protocol):
    def plan_next_action(
        self,
        state: AgentState,
        actions: Sequence[AgentActionCandidate],
    ) -> AgentActionCandidate: ...
