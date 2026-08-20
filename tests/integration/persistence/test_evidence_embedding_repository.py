import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.persistence.evidence_embedding_repository import (
    PostgreSQLEvidenceEmbeddingRepository,
)
from application_agent.adapters.persistence.models import (
    EvidenceEmbeddingModel,
    EvidenceItemModel,
    ProfileModel,
)
from application_agent.errors import ResourceNotFoundError


def _persist_evidence(factory: sessionmaker[Session]) -> None:
    evidence = EvidenceItemModel(
        evidence_id="ev-repository",
        claim="Built pipelines",
        technologies=["Python"],
        responsibilities=["Development"],
        source_reference="profile.json",
        verification_status="verified",
    )
    profile = ProfileModel(
        profile_id="embedding-repository-profile",
        role_preferences={},
        skills=[],
        work_experiences=[],
        projects=[],
        education=[],
        certifications=[],
        constraints={},
        evidence_items=[evidence],
    )
    with factory.begin() as session:
        session.add(profile)


def test_insert_and_update_embedding_by_business_evidence_id(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    _persist_evidence(persistence_session_factory)
    repository = PostgreSQLEvidenceEmbeddingRepository(persistence_session_factory)

    repository.upsert(evidence_id="ev-repository", model_name="model-a", embedding=[0.0] * 1024)
    repository.upsert(evidence_id="ev-repository", model_name="model-a", embedding=[0.5] * 1024)

    with persistence_session_factory() as session:
        assert session.scalar(select(func.count()).select_from(EvidenceEmbeddingModel)) == 1
        stored = session.scalar(select(EvidenceEmbeddingModel))
        assert stored is not None
        assert list(stored.embedding) == pytest.approx([0.5] * 1024)


def test_different_models_create_separate_embeddings(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    _persist_evidence(persistence_session_factory)
    repository = PostgreSQLEvidenceEmbeddingRepository(persistence_session_factory)

    repository.upsert(evidence_id="ev-repository", model_name="model-a", embedding=[0.0] * 1024)
    repository.upsert(evidence_id="ev-repository", model_name="model-b", embedding=[1.0] * 1024)

    with persistence_session_factory() as session:
        assert session.scalar(select(func.count()).select_from(EvidenceEmbeddingModel)) == 2


def test_unknown_evidence_id_raises_controlled_error(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    repository = PostgreSQLEvidenceEmbeddingRepository(persistence_session_factory)

    with pytest.raises(ResourceNotFoundError, match="Unknown evidence missing"):
        repository.upsert(evidence_id="missing", model_name="model-a", embedding=[0.0] * 1024)
