from typing import Annotated

from fastapi import APIRouter, Depends

from application_agent.api.dependencies import (
    get_analysis_repository,
    get_analyze_and_persist_use_case,
    get_candidate_profile,
)
from application_agent.api.schemas.analysis import (
    AnalysisRequest,
    AnalysisResponse,
    StoredAnalysisResponse,
    StoredMatchResponse,
)
from application_agent.application import AnalyzeAndPersistJobUseCase
from application_agent.domain.models import CandidateProfile
from application_agent.errors import ResourceNotFoundError
from application_agent.observability import bind_context
from application_agent.ports import AnalysisRepository

router = APIRouter(prefix="/api/v1/analyses", tags=["Analyses"])


@router.post("", response_model=AnalysisResponse)
def create_analysis(
    request: AnalysisRequest,
    use_case: Annotated[
        AnalyzeAndPersistJobUseCase,
        Depends(get_analyze_and_persist_use_case),
    ],
    profile: Annotated[CandidateProfile, Depends(get_candidate_profile)],
) -> AnalysisResponse:
    bind_context(job_id=request.job_id)
    result = use_case.analyze(
        job_text=request.job_text,
        profile=profile,
        job_id=request.job_id,
        source="api",
    )
    bind_context(analysis_id=result.analysis_id)
    return AnalysisResponse(
        analysis_id=result.analysis_id,
        job_id=result.report.job.job_id,
        total_score=result.report.fit_score.total_score,
        recommendation=result.report.recommendation.value,
    )


@router.get("/{analysis_id}", response_model=StoredAnalysisResponse)
def get_analysis(
    analysis_id: str,
    repository: Annotated[AnalysisRepository, Depends(get_analysis_repository)],
) -> StoredAnalysisResponse:
    bind_context(analysis_id=analysis_id)
    analysis = repository.get_by_analysis_id(analysis_id)
    if analysis is None:
        raise ResourceNotFoundError(f"Unknown analysis {analysis_id}")
    bind_context(job_id=analysis.job_id)
    return StoredAnalysisResponse(
        analysis_id=analysis.analysis_id,
        job_id=analysis.job_id,
        profile_id=analysis.profile_id,
        total_score=analysis.fit_score.total_score,
        recommendation=analysis.recommendation.value,
        matches=[
            StoredMatchResponse(
                requirement_id=match.requirement_id,
                status=match.status.value,
                evidence_ids=list(match.evidence_ids),
                confidence=match.confidence,
                human_review_required=match.human_review_required,
            )
            for match in analysis.matches
        ],
        created_at=analysis.created_at,
    )
