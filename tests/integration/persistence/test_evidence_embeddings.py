import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.persistence.models import (
    EvidenceEmbeddingModel,
    EvidenceItemModel,
    ProfileModel,
)


def _evidence() -> EvidenceItemModel:
    return EvidenceItemModel(
        evidence_id="ev-embedding",
        claim="Built a retrieval system",
        technologies=["Python"],
        responsibilities=["Implementation"],
        source_reference="profile.json",
        verification_status="verified",
    )


def _profile(evidence: EvidenceItemModel) -> ProfileModel:
    return ProfileModel(
        profile_id="embedding-profile",
        role_preferences={},
        skills=[],
        work_experiences=[],
        projects=[],
        education=[],
        certifications=[],
        constraints={},
        evidence_items=[evidence],
    )


def test_store_and_load_1024_dimensional_embedding(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    evidence = _evidence()
    expected = [float(index) / 1024 for index in range(1024)]
    evidence.embeddings.append(
        EvidenceEmbeddingModel(model_name="qwen3-embedding:0.6b", embedding=expected)
    )

    with persistence_session_factory.begin() as session:
        session.add(_profile(evidence))
        session.flush()
        embedding_id = evidence.embeddings[0].id

    with persistence_session_factory() as session:
        stored = session.get(EvidenceEmbeddingModel, embedding_id)

        assert stored is not None
        assert list(stored.embedding) == pytest.approx(expected)


def test_duplicate_model_for_evidence_is_rejected(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    evidence = _evidence()
    evidence.embeddings.extend(
        [
            EvidenceEmbeddingModel(model_name="same-model", embedding=[0.0] * 1024),
            EvidenceEmbeddingModel(model_name="same-model", embedding=[1.0] * 1024),
        ]
    )

    with pytest.raises(IntegrityError), persistence_session_factory.begin() as session:
        session.add(_profile(evidence))


def test_different_models_for_evidence_are_allowed(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    evidence = _evidence()
    evidence.embeddings.extend(
        [
            EvidenceEmbeddingModel(model_name="model-a", embedding=[0.0] * 1024),
            EvidenceEmbeddingModel(model_name="model-b", embedding=[1.0] * 1024),
        ]
    )

    with persistence_session_factory.begin() as session:
        session.add(_profile(evidence))

    assert len(evidence.embeddings) == 2
