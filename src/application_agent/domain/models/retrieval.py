"""Domain models used by evidence retrieval."""

from pydantic import BaseModel, Field

from application_agent.domain.models.types import NonEmptyStr


class EvidenceCandidate(BaseModel):
    """A scored reference to evidence, without making a match decision."""

    evidence_id: NonEmptyStr
    score: int = Field(ge=0)
    reasons: list[NonEmptyStr] = Field(default_factory=list)
