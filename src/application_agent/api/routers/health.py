from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from application_agent.api.dependencies import check_readiness
from application_agent.api.schemas.health import (
    HealthResponse,
    ReadinessResponse,
)

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
)
def health() -> HealthResponse:
    return HealthResponse(status="healthy")


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    tags=["System"],
)
def ready(
    response: Response,
    is_ready: Annotated[bool, Depends(check_readiness)],
) -> ReadinessResponse:
    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadinessResponse(status="not_ready")

    return ReadinessResponse(status="ready")
