from sqlalchemy import select
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.persistence.models import (
    EvidenceEmbeddingModel,
    EvidenceItemModel,
)
from application_agent.adapters.retrieval.limits import validate_top_k
from application_agent.domain.models import CandidateProfile, EvidenceCandidate, JobRequirement
from application_agent.errors import DatabaseUnavailableError, PersistenceError
from application_agent.ports import EmbeddingProvider, RetrievalProvider
from application_agent.requirement_embedding_text import RequirementEmbeddingTextBuilder


class PgVectorEvidenceRetriever(RetrievalProvider):
    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        session_factory: sessionmaker[Session],
        text_builder: RequirementEmbeddingTextBuilder,
        model_name: str,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._session_factory = session_factory
        self._text_builder = text_builder
        self._model_name = model_name

    def retrieve(
        self,
        requirement: JobRequirement,
        profile: CandidateProfile,
        top_k: int = 5,
    ) -> list[EvidenceCandidate]:
        validate_top_k(top_k)

        query_embedding = self._embedding_provider.embed(self._text_builder.build(requirement))
        distance = EvidenceEmbeddingModel.embedding.cosine_distance(query_embedding).label(
            "cosine_distance"
        )
        statement = (
            select(EvidenceItemModel.evidence_id, distance)
            .join(
                EvidenceEmbeddingModel,
                EvidenceEmbeddingModel.evidence_item_id == EvidenceItemModel.id,
            )
            .where(
                EvidenceEmbeddingModel.model_name == self._model_name,
                EvidenceItemModel.profile.has(profile_id=profile.profile_id),
            )
            .order_by(distance.asc(), EvidenceItemModel.evidence_id.asc())
            .limit(top_k)
        )
        try:
            with self._session_factory() as session:
                rows = session.execute(statement).all()
        except OperationalError as exc:
            raise DatabaseUnavailableError("Database is unavailable") from exc
        except SQLAlchemyError as exc:
            raise PersistenceError("Vector evidence retrieval failed") from exc

        candidates: list[EvidenceCandidate] = []
        for evidence_id, raw_distance in rows:
            similarity = 1.0 - float(raw_distance)
            score = max(0, round(similarity * 10_000))
            candidates.append(
                EvidenceCandidate(
                    evidence_id=evidence_id,
                    score=score,
                    reasons=[f"semantic vector match; cosine_similarity={similarity:.4f}"],
                )
            )
        return candidates
