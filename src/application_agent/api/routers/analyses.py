from typing import Annotated

from fastapi import APIRouter, Depends

from application_agent.api.dependencies import (
    get_analyze_job_use_case,
    get_candidate_profile,
)
from application_agent.api.schemas.analysis import (
    AnalysisRequest,
    AnalysisResponse,
)
from application_agent.application import AnalyzeJobUseCase
from application_agent.domain.models import CandidateProfile

router = APIRouter(
    prefix="/api/v1/analyses",
    tags=["Analyses"],
)


@router.post(
    "",
    response_model=AnalysisResponse,
)
def create_analysis(
    request: AnalysisRequest,
    use_case: Annotated[
        AnalyzeJobUseCase,
        Depends(get_analyze_job_use_case),
    ],
    profile: Annotated[
        CandidateProfile,
        Depends(get_candidate_profile),
    ],
) -> AnalysisResponse:
    report = use_case.analyze(
        job_text=request.job_text,
        profile=profile,
        job_id=request.job_id,
        source="api",
    )

    return AnalysisResponse(
        job_id=report.job.job_id,
        total_score=report.fit_score.total_score,
        recommendation=report.recommendation.value,
    )
