from dataclasses import dataclass, field
from time import perf_counter

from application_agent.adapters.retrieval.limits import validate_top_k
from application_agent.domain.models import CandidateProfile, EvidenceCandidate, JobRequirement
from application_agent.metrics import (
    RETRIEVAL_DURATION_SECONDS,
    RETRIEVAL_FAILURES_TOTAL,
    RETRIEVAL_REQUESTS_TOTAL,
)
from application_agent.observability import get_logger
from application_agent.ports import RetrievalProvider

RRF_K = 60
RRF_SCORE_SCALE = 1_000_000
FUSION_CANDIDATE_LIMIT = 5
logger = get_logger(__name__)


@dataclass(slots=True)
class _FusionEntry:
    keyword_rank: int | None = None
    vector_rank: int | None = None
    keyword_reasons: list[str] = field(default_factory=list)
    vector_reasons: list[str] = field(default_factory=list)

    @property
    def rrf_score(self) -> float:
        score = 0.0
        if self.keyword_rank is not None:
            score += 1 / (RRF_K + self.keyword_rank)
        if self.vector_rank is not None:
            score += 1 / (RRF_K + self.vector_rank)
        return score


class HybridEvidenceRetriever(RetrievalProvider):
    def __init__(
        self,
        keyword_retriever: RetrievalProvider,
        vector_retriever: RetrievalProvider,
    ) -> None:
        self._keyword_retriever = keyword_retriever
        self._vector_retriever = vector_retriever

    def retrieve(
        self,
        requirement: JobRequirement,
        profile: CandidateProfile,
        top_k: int = 5,
    ) -> list[EvidenceCandidate]:
        started_at = perf_counter()
        RETRIEVAL_REQUESTS_TOTAL.labels(retriever="hybrid").inc()
        try:
            validate_top_k(top_k)
            keyword_candidates = self._keyword_retriever.retrieve(
                requirement, profile, top_k=FUSION_CANDIDATE_LIMIT
            )
            vector_candidates = self._vector_retriever.retrieve(
                requirement, profile, top_k=FUSION_CANDIDATE_LIMIT
            )
            entries: dict[str, _FusionEntry] = {}
            self._add_ranking(entries, keyword_candidates, source="keyword")
            self._add_ranking(entries, vector_candidates, source="vector")
            ranked = sorted(entries.items(), key=lambda item: (-item[1].rrf_score, item[0]))
            result = [
                self._to_candidate(evidence_id, entry) for evidence_id, entry in ranked[:top_k]
            ]
        except Exception as error:
            duration_seconds = perf_counter() - started_at
            RETRIEVAL_FAILURES_TOTAL.labels(retriever="hybrid").inc()
            RETRIEVAL_DURATION_SECONDS.labels(retriever="hybrid", status="failure").observe(
                duration_seconds
            )
            logger.error(
                "retrieval.failed",
                retriever="hybrid",
                error_type=type(error).__name__,
                duration_ms=round(duration_seconds * 1000, 3),
            )
            raise
        duration_seconds = perf_counter() - started_at
        RETRIEVAL_DURATION_SECONDS.labels(retriever="hybrid", status="success").observe(
            duration_seconds
        )
        logger.info(
            "retrieval.completed",
            retriever="hybrid",
            candidate_count=len(result),
            top_k=top_k,
            duration_ms=round(duration_seconds * 1000, 3),
        )
        return result

    @staticmethod
    def _add_ranking(
        entries: dict[str, _FusionEntry],
        candidates: list[EvidenceCandidate],
        *,
        source: str,
    ) -> None:
        for rank, candidate in enumerate(candidates, start=1):
            entry = entries.setdefault(candidate.evidence_id, _FusionEntry())
            if source == "keyword" and entry.keyword_rank is None:
                entry.keyword_rank = rank
                entry.keyword_reasons = list(candidate.reasons)
            elif source == "vector" and entry.vector_rank is None:
                entry.vector_rank = rank
                entry.vector_reasons = list(candidate.reasons)

    @staticmethod
    def _to_candidate(evidence_id: str, entry: _FusionEntry) -> EvidenceCandidate:
        reasons = [
            "hybrid retrieval; "
            f"keyword_rank={entry.keyword_rank}; "
            f"vector_rank={entry.vector_rank}; "
            f"rrf_score={entry.rrf_score:.8f}"
        ]
        reasons.extend(f"keyword: {reason}" for reason in entry.keyword_reasons)
        reasons.extend(f"vector: {reason}" for reason in entry.vector_reasons)
        return EvidenceCandidate(
            evidence_id=evidence_id,
            score=round(entry.rrf_score * RRF_SCORE_SCALE),
            reasons=reasons,
        )
