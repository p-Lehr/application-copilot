import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.persistence.models import EvidenceItemModel, ProfileModel
from application_agent.adapters.persistence.profile_repository import PostgreSQLProfileRepository
from application_agent.domain.enums import VerificationStatus
from application_agent.domain.models import CandidateProfile, ExperienceEvidence
from application_agent.errors import PersistenceError


def evidence(evidence_id: str) -> ExperienceEvidence:
    return ExperienceEvidence(
        evidence_id=evidence_id,
        claim=f"Claim {evidence_id}",
        context="Professional project",
        organization="Example GmbH",
        technologies=["Python"],
        responsibilities=["Implementation"],
        source_reference="profile.json",
        verification_status=VerificationStatus.VERIFIED,
    )


def profile(*items: ExperienceEvidence) -> CandidateProfile:
    return CandidateProfile.model_validate(
        {
            "profile_id": "profile-1",
            "summary": "Data engineer",
            "role_preferences": {"preferred_roles": ["Data Engineer"]},
            "skills": [],
            "work_experiences": [{"company": "Example GmbH"}],
            "projects": [],
            "education": [],
            "certifications": [],
            "constraints": {"location": "Berlin"},
            "evidence_items": items,
        }
    )


def test_save_and_load_profile_with_evidence(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    repository = PostgreSQLProfileRepository(persistence_session_factory)
    expected = profile(evidence("ev-1"), evidence("ev-2"))

    repository.save(expected)

    assert repository.get_by_profile_id(expected.profile_id) == expected


def test_profile_update_does_not_duplicate_evidence(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    repository = PostgreSQLProfileRepository(persistence_session_factory)
    repository.save(profile(evidence("ev-1")))
    updated_evidence = evidence("ev-1").model_copy(update={"claim": "Updated claim"})
    updated = profile(updated_evidence, evidence("ev-2"))

    repository.save(updated)

    with persistence_session_factory() as session:
        assert session.scalar(select(func.count()).select_from(ProfileModel)) == 1
        assert session.scalar(select(func.count()).select_from(EvidenceItemModel)) == 2
    assert repository.get_by_profile_id("profile-1") == updated


def test_unknown_profile_returns_none(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    repository = PostgreSQLProfileRepository(persistence_session_factory)
    assert repository.get_by_profile_id("missing") is None


def test_profile_failure_rolls_back_all_rows(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    repository = PostgreSQLProfileRepository(persistence_session_factory)
    duplicate = evidence("duplicate")

    with pytest.raises(PersistenceError):
        repository.save(profile(duplicate, duplicate))

    with persistence_session_factory() as session:
        assert session.scalar(select(func.count()).select_from(ProfileModel)) == 0
        assert session.scalar(select(func.count()).select_from(EvidenceItemModel)) == 0
