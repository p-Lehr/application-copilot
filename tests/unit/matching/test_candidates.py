from application_agent.domain.enums import MatchStatus
from application_agent.domain.models import CandidateProfile, EvidenceCandidate, JobRequirement
from application_agent.matching.candidates import build_retrieval_candidate_dataset

from .test_evaluation import _case, _dataset, _profile


class RecordingRetriever:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def retrieve(
        self,
        requirement: JobRequirement,
        profile: CandidateProfile,
        top_k: int = 5,
    ) -> list[EvidenceCandidate]:
        self.calls.append((requirement.requirement_id, top_k))
        if requirement.requirement_id == "empty":
            return []
        return [EvidenceCandidate(evidence_id="X", score=1)]


def test_retrieval_candidate_export_preserves_rankings_and_empty_lists() -> None:
    dataset = _dataset(
        _case("ranked", MatchStatus.VERIFIED, ["A"]),
        _case("empty", MatchStatus.UNSUPPORTED),
    )
    retriever = RecordingRetriever()

    candidates = build_retrieval_candidate_dataset(
        retriever_name="Vector",
        retriever=retriever,
        dataset=dataset,
        profile=_profile(),
        top_k=5,
    )

    assert candidates.configuration_name == "vector_top5"
    assert candidates.retriever_name == "Vector"
    assert candidates.candidate_depth == 5
    assert candidates.number_of_cases == 2
    assert [case.candidate_evidence_ids for case in candidates.cases] == [["X"], []]
    assert retriever.calls == [("ranked", 5), ("empty", 5)]
