from application_agent.adapters.retrieval import HybridEvidenceRetriever
from application_agent.domain.enums import RequirementCategory, RequirementObligation
from application_agent.domain.models import (
    CandidateProfile,
    EvidenceCandidate,
    JobRequirement,
    RolePreferences,
)
from application_agent.retrieval.weighted_rrf import weighted_rrf_fuse


def _candidates(*evidence_ids: str) -> list[EvidenceCandidate]:
    return [EvidenceCandidate(evidence_id=evidence_id, score=1) for evidence_id in evidence_ids]


class _StubRetriever:
    def __init__(self, candidates: list[EvidenceCandidate]) -> None:
        self._candidates = candidates

    def retrieve(
        self, requirement: JobRequirement, profile: CandidateProfile, top_k: int = 5
    ) -> list[EvidenceCandidate]:
        return self._candidates[:top_k]


def _requirement() -> JobRequirement:
    return JobRequirement(
        requirement_id="req-1",
        description="test",
        normalized_name="test",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1,
        source_text="test",
    )


def _profile() -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1", summary="test", role_preferences=RolePreferences()
    )


def test_identical_weights_reproduce_normal_rrf() -> None:
    keyword = _candidates("A", "B", "C")
    vector = _candidates("B", "A", "D")
    expected = HybridEvidenceRetriever(_StubRetriever(keyword), _StubRetriever(vector)).retrieve(
        _requirement(), _profile(), top_k=5
    )

    actual = weighted_rrf_fuse(keyword, vector, keyword_weight=1, vector_weight=1, top_k=5)

    assert [candidate.evidence_id for candidate in actual] == [
        candidate.evidence_id for candidate in expected
    ]
    assert [candidate.score for candidate in actual] == [candidate.score for candidate in expected]


def test_higher_vector_weight_changes_ranking_deterministically() -> None:
    keyword = _candidates("A")
    vector = _candidates("B")

    equal = weighted_rrf_fuse(keyword, vector, keyword_weight=1, vector_weight=1, top_k=2)
    vector_weighted = weighted_rrf_fuse(keyword, vector, keyword_weight=1, vector_weight=2, top_k=2)

    assert [candidate.evidence_id for candidate in equal] == ["A", "B"]
    assert [candidate.evidence_id for candidate in vector_weighted] == ["B", "A"]


def test_fusion_deduplicates_candidates() -> None:
    result = weighted_rrf_fuse(
        _candidates("A", "B", "C"),
        _candidates("A", "D", "E"),
        keyword_weight=1,
        vector_weight=3,
        top_k=10,
    )

    assert len(result) == 5
    assert len({candidate.evidence_id for candidate in result}) == 5


def test_fusion_honors_top_k() -> None:
    result = weighted_rrf_fuse(
        _candidates("A", "B", "C"),
        _candidates("D", "E", "F"),
        keyword_weight=1,
        vector_weight=3,
        top_k=3,
    )

    assert len(result) == 3
