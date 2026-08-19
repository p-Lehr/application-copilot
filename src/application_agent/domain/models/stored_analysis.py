from datetime import datetime

from pydantic import BaseModel, Field

from application_agent.domain.enums import Recommendation
from application_agent.domain.models.matching import FitScore, RequirementMatch
from application_agent.domain.models.types import NonEmptyStr


class StoredAnalysis(BaseModel):
    analysis_id: NonEmptyStr
    job_id: NonEmptyStr
    profile_id: NonEmptyStr
    recommendation: Recommendation
    fit_score: FitScore
    matches: list[RequirementMatch] = Field(default_factory=list)
    metadata: dict[str, object] = Field(default_factory=dict)
    created_at: datetime
