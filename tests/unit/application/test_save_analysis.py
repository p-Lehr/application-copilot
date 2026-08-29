from uuid import UUID

import pytest

from application_agent.application import SaveAnalysisUseCase
from application_agent.domain.models import CandidateProfile, JobAdvertisement, JobFitReport
from application_agent.errors import PersistenceError

from .test_analyze_and_persist import (
    FakeAnalysisRepository,
    FakeJobRepository,
    FakeProfileRepository,
    profile,
    report,
)


def test_persists_typed_objects_in_existing_order_and_generates_uuid() -> None:
    events: list[str] = []
    expected_profile = profile()
    expected_report = report()

    class RecordingProfiles(FakeProfileRepository):
        received: CandidateProfile | None = None

        def save(self, profile: CandidateProfile) -> None:
            self.received = profile
            super().save(profile)

    class RecordingJobs(FakeJobRepository):
        received: JobAdvertisement | None = None

        def save(self, job: JobAdvertisement) -> None:
            self.received = job
            super().save(job)

    class RecordingAnalyses(FakeAnalysisRepository):
        received_report: JobFitReport | None = None
        received_profile_id: str | None = None

        def save(self, *, analysis_id: str, profile_id: str, report: JobFitReport) -> None:
            self.received_profile_id = profile_id
            self.received_report = report
            super().save(analysis_id=analysis_id, profile_id=profile_id, report=report)

    profiles = RecordingProfiles(events)
    jobs = RecordingJobs(events)
    analyses = RecordingAnalyses(events)

    analysis_id = SaveAnalysisUseCase(profiles, jobs, analyses).save(
        profile=expected_profile, report=expected_report
    )

    assert events == ["profile", "job", "analysis"]
    assert profiles.received is expected_profile
    assert jobs.received is expected_report.job
    assert analyses.received_report is expected_report
    assert analyses.received_profile_id == expected_profile.profile_id
    assert analyses.analysis_id == analysis_id
    assert str(UUID(analysis_id)) == analysis_id


def test_stops_at_first_persistence_failure() -> None:
    events: list[str] = []
    use_case = SaveAnalysisUseCase(
        FakeProfileRepository(events, PersistenceError("write failed")),
        FakeJobRepository(events),
        FakeAnalysisRepository(events),
    )

    with pytest.raises(PersistenceError, match="write failed"):
        use_case.save(profile=profile(), report=report())

    assert events == ["profile"]
