from dataclasses import dataclass
from uuid import uuid4

from application_agent.application.analyze_job import AnalyzeJobUseCase
from application_agent.domain.models import CandidateProfile, JobFitReport
from application_agent.ports import AnalysisRepository, JobRepository, ProfileRepository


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
        report = self._analyze_job.analyze(
            job_text=job_text,
            profile=profile,
            job_id=job_id,
            source=source,
        )
        self._profile_repository.save(profile)
        self._job_repository.save(report.job)
        analysis_id = str(uuid4())
        self._analysis_repository.save(
            analysis_id=analysis_id,
            profile_id=profile.profile_id,
            report=report,
        )
        return AnalyzeAndPersistResult(analysis_id=analysis_id, report=report)
