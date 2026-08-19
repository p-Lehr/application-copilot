import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.persistence import (
    PostgreSQLAnalysisRepository,
    PostgreSQLJobRepository,
    PostgreSQLProfileRepository,
)
from application_agent.adapters.persistence.models import (
    AnalysisModel,
    AnalysisScoreModel,
    MatchEvidenceModel,
    RequirementMatchModel,
)
from application_agent.domain.enums import (
    Recommendation,
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import (
    CandidateProfile,
    ExperienceEvidence,
    FitScore,
    JobAdvertisement,
    JobFitReport,
    JobRequirement,
    RequirementMatch,
)
from application_agent.errors import ResourceNotFoundError


def profile() -> CandidateProfile:
    item = ExperienceEvidence(
        evidence_id="ev-1",
        claim="Built Python services",
        context="Professional project",
        technologies=["Python"],
        source_reference="profile.json",
        verification_status=VerificationStatus.VERIFIED,
    )
    return CandidateProfile.model_validate(
        {
            "profile_id": "profile-1",
            "summary": "Data engineer",
            "role_preferences": {},
            "evidence_items": [item],
        }
    )


def job() -> JobAdvertisement:
    return JobAdvertisement(
        job_id="job-1",
        title="Data Engineer",
        company="Example GmbH",
        raw_text="Python required",
        source="test",
        parsed_requirements=[
            JobRequirement(
                requirement_id="req-1",
                description="Python",
                normalized_name="python",
                category=RequirementCategory.TECHNOLOGY,
                obligation=RequirementObligation.MUST,
                importance=1,
                source_text="Python required",
            )
        ],
    )


def report(match: RequirementMatch | None = None) -> JobFitReport:
    return JobFitReport(
        job=job(),
        matches=[
            match
            or RequirementMatch(
                requirement_id="req-1",
                status=VerificationStatus.VERIFIED,
                evidence_ids=["ev-1"],
                confidence=0.95,
                explanation="Direct evidence",
            )
        ],
        fit_score=FitScore(
            total_score=88,
            technical_score=90,
            experience_score=85,
            responsibility_score=86,
            preference_score=87,
            constraint_score=88,
            calculation_details={"version": "v1"},
        ),
        recommendation=Recommendation.APPLY,
        positioning_strategy="Lead with Python evidence",
        metadata={"must_coverage": 100},
    )


def seed(session_factory: sessionmaker[Session]) -> None:
    PostgreSQLProfileRepository(session_factory).save(profile())
    PostgreSQLJobRepository(session_factory).save(job())


def test_save_and_load_complete_analysis(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    seed(persistence_session_factory)
    repository = PostgreSQLAnalysisRepository(persistence_session_factory)

    repository.save(analysis_id="analysis-1", profile_id="profile-1", report=report())
    stored = repository.get_by_analysis_id("analysis-1")

    assert stored is not None
    assert stored.fit_score.total_score == 88
    assert stored.matches[0].requirement_id == "req-1"
    assert stored.matches[0].evidence_ids == ["ev-1"]
    with persistence_session_factory() as session:
        assert session.scalar(select(func.count()).select_from(AnalysisScoreModel)) == 1
        assert session.scalar(select(func.count()).select_from(RequirementMatchModel)) == 1
        assert session.scalar(select(func.count()).select_from(MatchEvidenceModel)) == 1


def test_unknown_analysis_returns_none(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    assert (
        PostgreSQLAnalysisRepository(persistence_session_factory).get_by_analysis_id("missing")
        is None
    )


@pytest.mark.parametrize(
    "invalid_match",
    [
        RequirementMatch(
            requirement_id="missing",
            status=VerificationStatus.UNSUPPORTED,
            confidence=0.2,
            explanation="Missing requirement",
        ),
        RequirementMatch(
            requirement_id="req-1",
            status=VerificationStatus.VERIFIED,
            evidence_ids=["missing"],
            confidence=0.9,
            explanation="Missing evidence",
        ),
    ],
)
def test_invalid_reference_rolls_back_complete_analysis(
    persistence_session_factory: sessionmaker[Session],
    invalid_match: RequirementMatch,
) -> None:
    seed(persistence_session_factory)
    repository = PostgreSQLAnalysisRepository(persistence_session_factory)

    with pytest.raises(ResourceNotFoundError):
        repository.save(
            analysis_id="analysis-invalid",
            profile_id="profile-1",
            report=report(invalid_match),
        )

    with persistence_session_factory() as session:
        assert session.scalar(select(func.count()).select_from(AnalysisModel)) == 0
        assert session.scalar(select(func.count()).select_from(AnalysisScoreModel)) == 0
        assert session.scalar(select(func.count()).select_from(RequirementMatchModel)) == 0
