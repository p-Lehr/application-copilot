from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from application_agent.errors import (
    AnalysisWorkflowError,
    DatabaseUnavailableError,
    EvidenceMatchingValidationError,
    FitScoringValidationError,
    InvalidStructuredOutputError,
    LLMProviderError,
    ModelTimeoutError,
    ModelUnavailableError,
    NoRequirementsExtractedError,
    PersistenceError,
    RejectedClaimError,
    ResourceNotFoundError,
)
from application_agent.observability import get_logger

logger = get_logger(__name__)


def _error_response(
    *,
    status_code: int,
    code: str,
    message: str,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "code": code,
            "message": message,
        },
    )


def _log_error(request: Request, exc: Exception) -> None:
    logger.warning(
        "http.request.handled_error",
        http_path=request.url.path,
        error_type=type(exc).__name__,
    )


async def handle_no_requirements(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    _log_error(request, exc)
    return _error_response(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        code="no_requirements_extracted",
        message="No job requirements could be extracted from the provided text.",
    )


async def handle_model_unavailable(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    _log_error(request, exc)
    return _error_response(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        code="model_unavailable",
        message="The LLM service is currently unavailable.",
    )


async def handle_model_timeout(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    _log_error(request, exc)
    return _error_response(
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        code="model_timeout",
        message="The LLM service did not respond in time.",
    )


async def handle_invalid_model_output(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    _log_error(request, exc)
    return _error_response(
        status_code=status.HTTP_502_BAD_GATEWAY,
        code="invalid_model_output",
        message="The LLM service returned an invalid response.",
    )


async def handle_llm_provider_error(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    _log_error(request, exc)
    return _error_response(
        status_code=status.HTTP_502_BAD_GATEWAY,
        code="llm_provider_error",
        message="The LLM service could not complete the request.",
    )


async def handle_analysis_failure(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    _log_error(request, exc)
    return _error_response(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        code="analysis_failed",
        message="The analysis could not be completed safely.",
    )


async def handle_database_unavailable(request: Request, exc: Exception) -> JSONResponse:
    _log_error(request, exc)
    return _error_response(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        code="database_unavailable",
        message="The database is currently unavailable.",
    )


async def handle_resource_not_found(request: Request, exc: Exception) -> JSONResponse:
    _log_error(request, exc)
    return _error_response(
        status_code=status.HTTP_404_NOT_FOUND,
        code="resource_not_found",
        message="The requested resource was not found.",
    )


async def handle_persistence_error(request: Request, exc: Exception) -> JSONResponse:
    _log_error(request, exc)
    return _error_response(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        code="persistence_error",
        message="The operation could not be persisted.",
    )


async def handle_unexpected_error(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    logger.error(
        "http.request.unhandled_error",
        http_path=request.url.path,
        error_type=type(exc).__name__,
    )
    return _error_response(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        code="internal_server_error",
        message="An unexpected internal error occurred.",
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(DatabaseUnavailableError, handle_database_unavailable)
    app.add_exception_handler(ResourceNotFoundError, handle_resource_not_found)
    app.add_exception_handler(PersistenceError, handle_persistence_error)
    app.add_exception_handler(
        NoRequirementsExtractedError,
        handle_no_requirements,
    )
    app.add_exception_handler(
        ModelUnavailableError,
        handle_model_unavailable,
    )
    app.add_exception_handler(
        ModelTimeoutError,
        handle_model_timeout,
    )
    app.add_exception_handler(
        InvalidStructuredOutputError,
        handle_invalid_model_output,
    )
    app.add_exception_handler(
        LLMProviderError,
        handle_llm_provider_error,
    )

    for error_type in (
        RejectedClaimError,
        AnalysisWorkflowError,
        EvidenceMatchingValidationError,
        FitScoringValidationError,
    ):
        app.add_exception_handler(
            error_type,
            handle_analysis_failure,
        )

    app.add_exception_handler(
        Exception,
        handle_unexpected_error,
    )
