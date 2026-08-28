from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from uuid import uuid4

from application_agent.application.analyze_job import AnalyzeJobUseCase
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


@dataclass(frozen=True, slots=True)
class AnalyzeAndPersistResult:
    analysis_id: str
    report: JobFitReport


class AnalyzeAndPersistJobUseCase:
    def __init__(
        self,
        analyze_job: AnalyzeJobUseCase,
        profile_repository: ProfileRepository,
        job_repository: JobRepository,
        analysis_repository: AnalysisRepository,
    ) -> None:
        self._analyze_job = analyze_job
        self._profile_repository = profile_repository
        self._job_repository = job_repository
        self._analysis_repository = analysis_repository

    def analyze(
        self,
        *,
        job_text: str,
        profile: CandidateProfile,
        job_id: str = "parsed_job",
        source: str = "provided_text",
    ) -> AnalyzeAndPersistResult:
        with bound_context(job_id=job_id):
            started_at = perf_counter()
            logger.info("analysis.started", source=source)
            try:
                report = self._analyze_job.analyze(
                    job_text=job_text,
                    profile=profile,
                    job_id=job_id,
                    source=source,
                )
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
                    logger.info(
                        "analysis.completed",
                        status="succeeded",
                        recommendation=report.recommendation.value,
                        duration_ms=round((perf_counter() - started_at) * 1000, 3),
                    )
            except Exception as error:
                logger.error(
                    "analysis.failed",
                    error_type=type(error).__name__,
                    duration_ms=round((perf_counter() - started_at) * 1000, 3),
                )
                raise
            return AnalyzeAndPersistResult(analysis_id=analysis_id, report=report)
