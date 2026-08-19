from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class AnalysisRequest(BaseModel):
    job_id: str = Field(min_length=1)
    job_text: str = Field(min_length=1)


class AnalysisResponse(BaseModel):
    analysis_id: str
    job_id: str
    total_score: float
    recommendation: Literal["APPLY", "CONSIDER", "SKIP"]


class StoredMatchResponse(BaseModel):
    requirement_id: str
    status: str
    evidence_ids: list[str]
    confidence: float
    human_review_required: bool


class StoredAnalysisResponse(BaseModel):
    analysis_id: str
    job_id: str
    profile_id: str
    total_score: float
    recommendation: Literal["APPLY", "CONSIDER", "SKIP"]
    matches: list[StoredMatchResponse]
    created_at: datetime
