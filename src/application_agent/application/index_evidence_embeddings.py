import logging
from dataclasses import dataclass
from time import monotonic

from application_agent.domain.models import CandidateProfile
from application_agent.evidence_embedding_text import EvidenceEmbeddingTextBuilder
from application_agent.ports import EmbeddingProvider, EvidenceEmbeddingRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EvidenceIndexingResult:
    indexed: int


class IndexEvidenceEmbeddingsUseCase:
    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        embedding_repository: EvidenceEmbeddingRepository,
        text_builder: EvidenceEmbeddingTextBuilder,
        model_name: str,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._embedding_repository = embedding_repository
        self._text_builder = text_builder
        self._model_name = model_name

    def index_profile(self, profile: CandidateProfile) -> EvidenceIndexingResult:
        started_at = monotonic()
        logger.info(
            "Evidence indexing started profile_id=%s model=%s evidence_items=%d",
            profile.profile_id,
            self._model_name,
            len(profile.evidence_items),
        )
        indexed = 0
        try:
            for evidence in profile.evidence_items:
                embedding = self._embedding_provider.embed(self._text_builder.build(evidence))
                self._embedding_repository.upsert(
                    evidence_id=evidence.evidence_id,
                    model_name=self._model_name,
                    embedding=embedding,
                )
                indexed += 1
        except Exception as error:
            logger.error(
                "Evidence indexing failed profile_id=%s model=%s indexed=%d error=%s",
                profile.profile_id,
                self._model_name,
                indexed,
                type(error).__name__,
            )
            raise
        logger.info(
            "Evidence indexing succeeded profile_id=%s model=%s indexed=%d duration_seconds=%.3f",
            profile.profile_id,
            self._model_name,
            indexed,
            monotonic() - started_at,
        )
        return EvidenceIndexingResult(indexed=indexed)
