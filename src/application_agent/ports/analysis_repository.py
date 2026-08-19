from typing import Protocol

from application_agent.domain.models import JobFitReport, StoredAnalysis


class AnalysisRepository(Protocol):
    def save(self, *, analysis_id: str, profile_id: str, report: JobFitReport) -> None: ...

    def get_by_analysis_id(self, analysis_id: str) -> StoredAnalysis | None: ...
