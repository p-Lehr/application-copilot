"""Application orchestration for safely persisting a completed analysis."""

from collections.abc import Callable
from time import perf_counter
from uuid import uuid4

from application_agent.domain.models import CandidateProfile, JobFitReport
from application_agent.metrics import (
    PERSISTENCE_DURATION_SECONDS,
    PERSISTENCE_FAILURES_TOTAL,
    PERSISTENCE_OPERATIONS_TOTAL,
)
from application_agent.observability import bound_context, get_logger
from application_agent.ports import AnalysisRepository, JobRepository, ProfileRepository

logger = get_logger(__name__)


def _persist[ResultT](operation: str, action: Callable[[], ResultT]) -> ResultT:
    started_at = perf_counter()
    PERSISTENCE_OPERATIONS_TOTAL.labels(operation=operation).inc()
    try:
        result = action()
    except Exception as error:
        duration_seconds = perf_counter() - started_at
        PERSISTENCE_FAILURES_TOTAL.labels(operation=operation).inc()
        PERSISTENCE_DURATION_SECONDS.labels(operation=operation, status="failure").observe(
            duration_seconds
        )
        logger.error(
            "persistence.failed",
            operation=operation,
            error_type=type(error).__name__,
            duration_ms=round(duration_seconds * 1000, 3),
        )
        raise
    duration_seconds = perf_counter() - started_at
    PERSISTENCE_DURATION_SECONDS.labels(operation=operation, status="success").observe(
        duration_seconds
    )
    logger.info(
        "persistence.completed",
        operation=operation,
        status="succeeded",
        duration_ms=round(duration_seconds * 1000, 3),
    )
    return result


class SaveAnalysisUseCase:
    """Persist the profile, job, and completed report using existing repository ports."""

    def __init__(
        self,
        profile_repository: ProfileRepository,
        job_repository: JobRepository,
        analysis_repository: AnalysisRepository,
    ) -> None:
        self._profile_repository = profile_repository
        self._job_repository = job_repository
        self._analysis_repository = analysis_repository

    def save(self, *, profile: CandidateProfile, report: JobFitReport) -> str:
        _persist("profile.save", lambda: self._profile_repository.save(profile))
        _persist("job.save", lambda: self._job_repository.save(report.job))
        analysis_id = str(uuid4())
        with bound_context(analysis_id=analysis_id):
            _persist(
                "analysis.save",
                lambda: self._analysis_repository.save(
                    analysis_id=analysis_id,
                    profile_id=profile.profile_id,
                    report=report,
                ),
            )
        return analysis_id
