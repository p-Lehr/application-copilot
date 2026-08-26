"""Evaluation-only weighted reciprocal rank fusion."""

from application_agent.adapters.retrieval.hybrid import RRF_K, RRF_SCORE_SCALE
from application_agent.domain.models import EvidenceCandidate


def weighted_rrf_fuse(
    keyword_candidates: list[EvidenceCandidate],
    vector_candidates: list[EvidenceCandidate],
    *,
    keyword_weight: float,
    vector_weight: float,
    top_k: int,
) -> list[EvidenceCandidate]:
    """Fuse precomputed rankings without changing either source retriever."""
    if keyword_weight <= 0 or vector_weight <= 0:
        raise ValueError("RRF weights must be positive")
    if top_k < 1:
        raise ValueError("top_k must be positive")

    scores: dict[str, float] = {}
    reasons: dict[str, list[str]] = {}
    for source, candidates, weight in (
        ("keyword", keyword_candidates, keyword_weight),
        ("vector", vector_candidates, vector_weight),
    ):
        seen: set[str] = set()
        for rank, candidate in enumerate(candidates, start=1):
            if candidate.evidence_id in seen:
                continue
            seen.add(candidate.evidence_id)
            contribution = weight / (RRF_K + rank)
            scores[candidate.evidence_id] = scores.get(candidate.evidence_id, 0.0) + contribution
            reasons.setdefault(candidate.evidence_id, []).append(
                f"{source}_rank={rank}; weight={weight:g}; contribution={contribution:.8f}"
            )

    ranked_ids = sorted(scores, key=lambda evidence_id: (-scores[evidence_id], evidence_id))
    return [
        EvidenceCandidate(
            evidence_id=evidence_id,
            score=round(scores[evidence_id] * RRF_SCORE_SCALE),
            reasons=["evaluation-only weighted RRF", *reasons[evidence_id]],
        )
        for evidence_id in ranked_ids[:top_k]
    ]
