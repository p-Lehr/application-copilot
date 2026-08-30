"""Python-controlled identity of a possible next agent action."""

from pydantic import BaseModel, ConfigDict

from application_agent.domain.models.types import NonEmptyStr


class AgentActionCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool_name: NonEmptyStr
    target_requirement_id: NonEmptyStr | None = None
