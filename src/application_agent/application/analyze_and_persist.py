from dataclasses import dataclass
from time import perf_counter

from application_agent.application.analyze_job import AnalyzeJobUseCase
from application_agent.application.save_analysis import SaveAnalysisUseCase
from application_agent.domain.models import CandidateProfile, JobFitReport
from application_agent.observability import bound_context, get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class AnalyzeAndPersistResult:
    analysis_id: str
    report: JobFitReport


class AnalyzeAndPersistJobUseCase:
    def __init__(
        self,
        analyze_job: AnalyzeJobUseCase,
        save_analysis: SaveAnalysisUseCase,
    ) -> None:
        self._analyze_job = analyze_job
        self._save_analysis = save_analysis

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
                analysis_id = self._save_analysis.save(profile=profile, report=report)
                with bound_context(analysis_id=analysis_id):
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
