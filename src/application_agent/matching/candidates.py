"""Evaluation-only exports of explicit retrieval candidates for matching."""

from application_agent.domain.models import CandidateProfile
from application_agent.matching.evaluation import (
    MatchingCandidateCase,
    MatchingCandidateDataset,
    MatchingEvaluationDataset,
)
from application_agent.ports import RetrievalProvider


def build_retrieval_candidate_dataset(
    *,
    retriever_name: str,
    retriever: RetrievalProvider,
    dataset: MatchingEvaluationDataset,
    profile: CandidateProfile,
    top_k: int,
) -> MatchingCandidateDataset:
    """Run one unchanged retriever without consulting matching ground truth."""
    cases: list[MatchingCandidateCase] = []
    for case in dataset.cases:
        retrieved = retriever.retrieve(case.requirement, profile, top_k=top_k)
        cases.append(
            MatchingCandidateCase(
                case_id=case.case_id,
                candidate_evidence_ids=[candidate.evidence_id for candidate in retrieved],
            )
        )
    normalized_name = retriever_name.casefold()
    return MatchingCandidateDataset(
        candidate_source="explicit",
        configuration_name=f"{normalized_name}_top{top_k}",
        retriever_name=retriever_name,
        candidate_depth=top_k,
        number_of_cases=len(cases),
        cases=cases,
    )
