"""Build Matching V1 labeling templates from Retrieval V2 ground truth."""

from application_agent.matching.evaluation import (
    MatchingEvaluationCase,
    MatchingEvaluationDataset,
)
from application_agent.retrieval.evaluation import RetrievalEvaluationDataset


def build_matching_labeling_template(
    retrieval_dataset: RetrievalEvaluationDataset,
) -> MatchingEvaluationDataset:
    """Copy retrieval ground truth without deriving any expected match status."""
    cases: list[MatchingEvaluationCase] = []
    for case in retrieval_dataset.cases:
        if case.ground_truth_requirement_ref is None:
            raise ValueError(f"Case {case.case_id} has no ground_truth_requirement_ref")
        cases.append(
            MatchingEvaluationCase(
                case_id=case.case_id,
                ground_truth_requirement_ref=case.ground_truth_requirement_ref,
                requirement=case.requirement,
                relevant_evidence_ids=case.relevant_evidence_ids,
                expected_match_status=None,
                human_note=None,
            )
        )
    return MatchingEvaluationDataset(
        evaluation_version="matching_v1",
        labeling_status="unlabeled",
        notes=(
            "Generated from Retrieval Ground Truth V2. expected_match_status requires "
            "independent manual labeling and was not derived from relevant_evidence_ids."
        ),
        cases=cases,
    )
