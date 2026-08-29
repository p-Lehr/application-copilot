from typing import cast
from uuid import UUID

import pytest
from prometheus_client import REGISTRY

from application_agent.application import (
    AnalyzeAndPersistJobUseCase,
    AnalyzeJobUseCase,
    SaveAnalysisUseCase,
)
from application_agent.domain.enums import Recommendation
from application_agent.domain.models import (
    CandidateProfile,
    FitScore,
    JobAdvertisement,
    JobFitReport,
)
from application_agent.errors import PersistenceError


def profile() -> CandidateProfile:
    return CandidateProfile.model_validate(
        {
            "profile_id": "profile-1",
            "summary": "Data engineer",
            "role_preferences": {},
        }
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


class FakeCore:
    def __init__(self, events: list[str], result: JobFitReport) -> None:
        self._events = events
        self._result = result

    def analyze(self, **_: object) -> JobFitReport:
        self._events.append("core")
        return self._result


class FakeProfileRepository:
    def __init__(self, events: list[str], error: Exception | None = None) -> None:
        self._events = events
        self._error = error

    def save(self, profile: CandidateProfile) -> None:
        self._events.append("profile")
        if self._error:
            raise self._error

    def get_by_profile_id(self, profile_id: str) -> CandidateProfile | None:
        return None


class FakeJobRepository:
    def __init__(self, events: list[str]) -> None:
        self._events = events

    def save(self, job: JobAdvertisement) -> None:
        self._events.append("job")

    def get_by_job_id(self, job_id: str) -> JobAdvertisement | None:
        return None


class FakeAnalysisRepository:
    def __init__(self, events: list[str]) -> None:
        self._events = events
        self.analysis_id: str | None = None

    def save(self, *, analysis_id: str, profile_id: str, report: JobFitReport) -> None:
        self._events.append("analysis")
        self.analysis_id = analysis_id

    def get_by_analysis_id(self, analysis_id: str) -> None:
        return None


def test_analyzes_and_persists_in_order_and_returns_uuid() -> None:
    events: list[str] = []
    expected_report = report()
    analyses = FakeAnalysisRepository(events)
    use_case = AnalyzeAndPersistJobUseCase(
        cast(AnalyzeJobUseCase, FakeCore(events, expected_report)),
        SaveAnalysisUseCase(FakeProfileRepository(events), FakeJobRepository(events), analyses),
    )

    result = use_case.analyze(job_text="Job text", profile=profile(), job_id="job-1")

    assert events == ["core", "profile", "job", "analysis"]
    assert result.report is expected_report
    assert analyses.analysis_id == result.analysis_id
    assert str(UUID(result.analysis_id)) == result.analysis_id


def test_core_error_is_not_swallowed() -> None:
    class FailingCore:
        def analyze(self, **_: object) -> JobFitReport:
            raise RuntimeError("core failed")

    use_case = AnalyzeAndPersistJobUseCase(
        cast(AnalyzeJobUseCase, FailingCore()),
        SaveAnalysisUseCase(
            FakeProfileRepository([]), FakeJobRepository([]), FakeAnalysisRepository([])
        ),
    )

    with pytest.raises(RuntimeError, match="core failed"):
        use_case.analyze(job_text="Job text", profile=profile())


def test_persistence_error_is_not_swallowed() -> None:
    events: list[str] = []
    use_case = AnalyzeAndPersistJobUseCase(
        cast(AnalyzeJobUseCase, FakeCore(events, report())),
        SaveAnalysisUseCase(
            FakeProfileRepository(events, PersistenceError("write failed")),
            FakeJobRepository(events),
            FakeAnalysisRepository(events),
        ),
    )

    labels = {"operation": "profile.save"}
    operations_before = (
        REGISTRY.get_sample_value("application_persistence_operations_total", labels) or 0.0
    )
    failures_before = (
        REGISTRY.get_sample_value("application_persistence_failures_total", labels) or 0.0
    )
    histogram_before = (
        REGISTRY.get_sample_value(
            "application_persistence_duration_seconds_count",
            {**labels, "status": "failure"},
        )
        or 0.0
    )
    with pytest.raises(PersistenceError, match="write failed"):
        use_case.analyze(job_text="Job text", profile=profile())
    assert events == ["core", "profile"]
    assert REGISTRY.get_sample_value("application_persistence_operations_total", labels) == (
        operations_before + 1
    )
    assert REGISTRY.get_sample_value("application_persistence_failures_total", labels) == (
        failures_before + 1
    )
    assert (
        REGISTRY.get_sample_value(
            "application_persistence_duration_seconds_count", {**labels, "status": "failure"}
        )
        == histogram_before + 1
    )
