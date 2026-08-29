"""Structured request for a later human-review workflow."""

from typing import Annotated

from pydantic import BaseModel, StringConstraints

from application_agent.domain.enums import RequirementCategory
from application_agent.domain.models.types import NonEmptyStr

ReviewReason = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=500),
]


class HumanReviewRequest(BaseModel):
    """A side-effect-free marker that one requirement needs human review."""

    requirement_id: NonEmptyStr
    category: RequirementCategory
    reason: ReviewReason
