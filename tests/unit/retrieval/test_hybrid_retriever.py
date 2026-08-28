import pytest
from prometheus_client import REGISTRY

from application_agent.adapters.retrieval import HybridEvidenceRetriever
from application_agent.adapters.retrieval.hybrid import RRF_K, RRF_SCORE_SCALE
from application_agent.domain.enums import RequirementCategory, RequirementObligation
from application_agent.domain.models import (
    CandidateProfile,
    EvidenceCandidate,
    JobRequirement,
    RolePreferences,
)
from application_agent.ports import RetrievalProvider


def _requirement() -> JobRequirement:
    return JobRequirement(
        requirement_id="req-1",
        description="AWS pipelines",
        normalized_name="AWS Pipelines",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="AWS pipelines",
    )


def _profile() -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Profile",
        role_preferences=RolePreferences(),
    )


def _candidate(evidence_id: str, source: str) -> EvidenceCandidate:
    return EvidenceCandidate(evidence_id=evidence_id, score=1, reasons=[f"{source} reason"])


class StubRetriever:
    def __init__(
        self,
        evidence_ids: list[str],
        *,
        source: str,
        error: Exception | None = None,
    ) -> None:
        self._evidence_ids = evidence_ids
        self._source = source
        self._error = error
        self.top_k_values: list[int] = []

    def retrieve(
        self,
        requirement: JobRequirement,
        profile: CandidateProfile,
        top_k: int = 5,
    ) -> list[EvidenceCandidate]:
        self.top_k_values.append(top_k)
        if self._error is not None:
            raise self._error
        return [_candidate(evidence_id, self._source) for evidence_id in self._evidence_ids[:top_k]]


def _hybrid(
    keyword_ids: list[str], vector_ids: list[str]
) -> tuple[HybridEvidenceRetriever, StubRetriever, StubRetriever]:
    keyword = StubRetriever(keyword_ids, source="keyword")
    vector = StubRetriever(vector_ids, source="vector")
    return HybridEvidenceRetriever(keyword, vector), keyword, vector


def test_overlapping_rankings_are_fused_and_deduplicated() -> None:
    retriever, keyword, vector = _hybrid(["A", "B", "C"], ["B", "A", "D"])

    result = retriever.retrieve(_requirement(), _profile())

    assert [item.evidence_id for item in result] == ["A", "B", "C", "D"]
    assert len({item.evidence_id for item in result}) == 4
    expected_shared_score = round((1 / (RRF_K + 1) + 1 / (RRF_K + 2)) * RRF_SCORE_SCALE)
    assert result[0].score == expected_shared_score
    assert result[1].score == expected_shared_score
    assert keyword.top_k_values == [5]
    assert vector.top_k_values == [5]


def test_disjoint_rankings_include_single_source_candidates_and_apply_top_k() -> None:
    retriever, _, _ = _hybrid(["A", "B"], ["C", "D"])

    result = retriever.retrieve(_requirement(), _profile(), top_k=3)

    assert [item.evidence_id for item in result] == ["A", "C", "B"]
    assert result[0].score == round(1 / (RRF_K + 1) * RRF_SCORE_SCALE)
    assert "keyword_rank=1" in result[0].reasons[0]
    assert "vector_rank=None" in result[0].reasons[0]
    assert "keyword_rank=None" in result[1].reasons[0]
    assert "vector_rank=1" in result[1].reasons[0]


def test_reasons_preserve_both_sources_and_ranks() -> None:
    retriever, _, _ = _hybrid(["A"], ["A"])

    candidate = retriever.retrieve(_requirement(), _profile())[0]

    assert "keyword_rank=1" in candidate.reasons[0]
    assert "vector_rank=1" in candidate.reasons[0]
    assert "rrf_score=" in candidate.reasons[0]
    assert candidate.reasons[1:] == ["keyword: keyword reason", "vector: vector reason"]


def test_equal_scores_use_evidence_id_as_tie_break() -> None:
    retriever, _, _ = _hybrid(["B"], ["A"])

    assert [item.evidence_id for item in retriever.retrieve(_requirement(), _profile())] == [
        "A",
        "B",
    ]


def test_top_k_ten_is_accepted_without_changing_fusion_candidate_limit() -> None:
    retriever, keyword, vector = _hybrid(
        [f"K{index}" for index in range(5)],
        [f"V{index}" for index in range(5)],
    )

    result = retriever.retrieve(_requirement(), _profile(), top_k=10)

    assert len(result) == 10
    assert keyword.top_k_values == [5]
    assert vector.top_k_values == [5]


@pytest.mark.parametrize("top_k", [0, 11])
def test_invalid_top_k_is_rejected_before_sub_retrievers(top_k: int) -> None:
    retriever, keyword, vector = _hybrid([], [])

    with pytest.raises(ValueError, match="between 1 and 10"):
        retriever.retrieve(_requirement(), _profile(), top_k=top_k)

    assert keyword.top_k_values == []
    assert vector.top_k_values == []


def test_sub_retriever_error_is_not_swallowed() -> None:
    error = RuntimeError("vector failed")
    keyword = StubRetriever(["A"], source="keyword")
    vector = StubRetriever([], source="vector", error=error)
    retriever: RetrievalProvider = HybridEvidenceRetriever(keyword, vector)

    labels = {"retriever": "hybrid"}
    requests_before = REGISTRY.get_sample_value("application_retrieval_requests_total", labels) or 0
    failures_before = REGISTRY.get_sample_value("application_retrieval_failures_total", labels) or 0
    histogram_before = (
        REGISTRY.get_sample_value(
            "application_retrieval_duration_seconds_count", {**labels, "status": "failure"}
        )
        or 0
    )
    with pytest.raises(RuntimeError, match="vector failed") as error_info:
        retriever.retrieve(_requirement(), _profile())

    assert error_info.value is error
    assert REGISTRY.get_sample_value("application_retrieval_requests_total", labels) == (
        requests_before + 1
    )
    assert REGISTRY.get_sample_value("application_retrieval_failures_total", labels) == (
        failures_before + 1
    )
    assert (
        REGISTRY.get_sample_value(
            "application_retrieval_duration_seconds_count", {**labels, "status": "failure"}
        )
        == histogram_before + 1
    )
