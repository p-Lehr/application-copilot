from typing import Literal

from pydantic import BaseModel, Field


class AnalysisRequest(BaseModel):
    job_id: str = Field(min_length=1)
    job_text: str = Field(min_length=1)


class AnalysisResponse(BaseModel):
    job_id: str
    total_score: float
    recommendation: Literal["APPLY", "CONSIDER", "SKIP"]
