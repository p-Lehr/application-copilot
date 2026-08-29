"""Tool adapter for safe application-level analysis persistence."""

from typing import Protocol

from pydantic import BaseModel

from application_agent.domain.models import CandidateProfile, JobFitReport
from application_agent.domain.models.types import NonEmptyStr


class AnalysisSavingService(Protocol):
    """Narrow application capability required by the tool adapter."""

    def save(self, *, profile: CandidateProfile, report: JobFitReport) -> str: ...


class SaveAnalysisInput(BaseModel):
    candidate_profile: CandidateProfile
    report: JobFitReport


class SaveAnalysisOutput(BaseModel):
    analysis_id: NonEmptyStr


class SaveAnalysisTool:
    """Delegate persistence of a typed completed analysis to the application layer."""

    name = "save_analysis"
    description = "Persist a completed job analysis and return its generated analysis ID."
    input_model = SaveAnalysisInput
    output_model = SaveAnalysisOutput

    def __init__(self, save_analysis: AnalysisSavingService) -> None:
        self._save_analysis = save_analysis

    def execute(self, tool_input: SaveAnalysisInput) -> SaveAnalysisOutput:
        analysis_id = self._save_analysis.save(
            profile=tool_input.candidate_profile,
            report=tool_input.report,
        )
        return self.output_model(analysis_id=analysis_id)
