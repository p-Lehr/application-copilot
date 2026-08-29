from typing import cast

import pytest
from pydantic import BaseModel

from application_agent.domain.enums import Recommendation
from application_agent.domain.models import (
    CandidateProfile,
    FitScore,
    JobAdvertisement,
    JobFitReport,
    RolePreferences,
)
from application_agent.errors import PersistenceError
from application_agent.tools import (
    SaveAnalysisInput,
    SaveAnalysisOutput,
    SaveAnalysisTool,
    Tool,
    ToolRegistry,
)


def profile() -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Data engineer",
        role_preferences=RolePreferences(),
    )


def report() -> JobFitReport:
    return JobFitReport(
        job=JobAdvertisement(
            job_id="job-1",
            title="Data Engineer",
            company="Example",
            raw_text="Job text",
            source="test",
        ),
        fit_score=FitScore(
            total_score=75,
            technical_score=75,
            experience_score=75,
            responsibility_score=75,
            preference_score=75,
            constraint_score=75,
        ),
        recommendation=Recommendation.APPLY,
        positioning_strategy="Use verified evidence",
    )


class StubAnalysisSaver:
    def __init__(
        self,
        analysis_id: str = "generated-analysis-id",
        error: Exception | None = None,
    ) -> None:
        self.analysis_id = analysis_id
        self.error = error
        self.calls: list[tuple[CandidateProfile, JobFitReport]] = []

    def save(self, *, profile: CandidateProfile, report: JobFitReport) -> str:
        self.calls.append((profile, report))
        if self.error is not None:
            raise self.error
        return self.analysis_id


def test_tool_contract_schema_and_safe_input_surface() -> None:
    tool = SaveAnalysisTool(StubAnalysisSaver())
    typed_tool = cast(Tool[SaveAnalysisInput, SaveAnalysisOutput], tool)
    registry = ToolRegistry()
    registry.register(tool)

    assert typed_tool.name == "save_analysis"
    assert issubclass(typed_tool.input_model, BaseModel)
    assert issubclass(typed_tool.output_model, BaseModel)
    assert set(typed_tool.input_model.model_fields) == {"candidate_profile", "report"}
    definition = registry.definitions()[0]
    assert definition.input_schema == typed_tool.input_model.model_json_schema()
    assert definition.output_schema == typed_tool.output_model.model_json_schema()
    assert set(definition.input_schema["properties"]) == {"candidate_profile", "report"}


def test_tool_delegates_once_and_transports_application_generated_id() -> None:
    saver = StubAnalysisSaver("application-generated-id")
    expected_profile = profile()
    expected_report = report()
    tool_input = SaveAnalysisInput(
        candidate_profile=expected_profile,
        report=expected_report,
    )

    output = SaveAnalysisTool(saver).execute(tool_input)

    assert saver.calls == [(tool_input.candidate_profile, tool_input.report)]
    assert saver.calls[0][0] is expected_profile
    assert saver.calls[0][1] is expected_report
    assert output.analysis_id == "application-generated-id"


def test_persistence_errors_are_not_swallowed() -> None:
    error = PersistenceError("controlled persistence failure")
    tool = SaveAnalysisTool(StubAnalysisSaver(error=error))

    with pytest.raises(PersistenceError) as error_info:
        tool.execute(SaveAnalysisInput(candidate_profile=profile(), report=report()))

    assert error_info.value is error
