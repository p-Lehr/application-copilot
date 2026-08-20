from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.persistence.models import (
    EvidenceEmbeddingModel,
    EvidenceItemModel,
    ProfileModel,
)
from application_agent.adapters.retrieval import PgVectorEvidenceRetriever
from application_agent.domain.enums import RequirementCategory, RequirementObligation
from application_agent.domain.models import CandidateProfile, JobRequirement, RolePreferences
from application_agent.requirement_embedding_text import RequirementEmbeddingTextBuilder


class FixedEmbeddingProvider:
    def embed(self, text: str) -> list[float]:
        return [1.0] + [0.0] * 1023


def _requirement() -> JobRequirement:
    return JobRequirement(
        requirement_id="req-vector",
        description="Cloud data pipelines",
        normalized_name="Cloud Data Pipelines",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="Cloud data pipelines",
    )


def _domain_profile() -> CandidateProfile:
    return CandidateProfile(
        profile_id="vector-profile",
        summary="Vector test profile",
        role_preferences=RolePreferences(),
    )


def _persist_vectors(factory: sessionmaker[Session]) -> None:
    vectors = {
        "ev-best": [1.0, 0.0],
        "ev-second": [0.8, 0.6],
        "ev-third": [0.0, 1.0],
    }
    evidence_items: list[EvidenceItemModel] = []
    for evidence_id, prefix in vectors.items():
        vector = prefix + [0.0] * 1022
        evidence_items.append(
            EvidenceItemModel(
                evidence_id=evidence_id,
                claim=evidence_id,
                context="Test context",
                technologies=[],
                responsibilities=[],
                source_reference="test",
                verification_status="verified",
                embeddings=[EvidenceEmbeddingModel(model_name="model-a", embedding=vector)],
            )
        )
    evidence_items[-1].embeddings.append(
        EvidenceEmbeddingModel(
            model_name="other-model",
            embedding=[1.0] + [0.0] * 1023,
        )
    )
    profile = ProfileModel(
        profile_id="vector-profile",
        role_preferences={},
        skills=[],
        work_experiences=[],
        projects=[],
        education=[],
        certifications=[],
        constraints={},
        evidence_items=evidence_items,
    )
    with factory.begin() as session:
        session.add(profile)


def test_exact_cosine_ranking_top_k_model_filter_and_mapping(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    _persist_vectors(persistence_session_factory)
    retriever = PgVectorEvidenceRetriever(
        FixedEmbeddingProvider(),
        persistence_session_factory,
        RequirementEmbeddingTextBuilder(),
        "model-a",
    )

    candidates = retriever.retrieve(_requirement(), _domain_profile(), top_k=2)

    assert [candidate.evidence_id for candidate in candidates] == ["ev-best", "ev-second"]
    assert candidates[0].score == 10_000
    assert candidates[1].score == 8_000


def test_missing_model_returns_empty_list(
    persistence_session_factory: sessionmaker[Session],
) -> None:
    _persist_vectors(persistence_session_factory)
    retriever = PgVectorEvidenceRetriever(
        FixedEmbeddingProvider(),
        persistence_session_factory,
        RequirementEmbeddingTextBuilder(),
        "missing-model",
    )

    assert retriever.retrieve(_requirement(), _domain_profile()) == []
