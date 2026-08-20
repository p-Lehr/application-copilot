from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from application_agent.domain.models import CandidateProfile, JobRequirement
from application_agent.ports import RetrievalProvider

EVALUATION_TOP_K = 5


class RetrievalEvaluationCase(BaseModel):
    case_id: str = Field(min_length=1)
    requirement: JobRequirement
    relevant_evidence_ids: list[str] = Field(min_length=1)
    notes: str | None = None

    @model_validator(mode="after")
    def relevant_ids_are_unique(self) -> RetrievalEvaluationCase:
        if len(self.relevant_evidence_ids) != len(set(self.relevant_evidence_ids)):
            raise ValueError("relevant_evidence_ids must not contain duplicates")
        return self


class RetrievalEvaluationDataset(BaseModel):
    evaluation_version: str = Field(min_length=1)
    labeling_status: str = Field(min_length=1)
    notes: str | None = None
    cases: list[RetrievalEvaluationCase]

    @model_validator(mode="after")
    def case_ids_are_unique(self) -> RetrievalEvaluationDataset:
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("case_id must be unique")
        return self


class RetrievalMetrics(BaseModel):
    recall_at_5: float = Field(ge=0, le=1)
    precision_at_5: float = Field(ge=0, le=1)
    reciprocal_rank: float = Field(ge=0, le=1)
    hit_at_5: int = Field(ge=0, le=1)


class RetrievalCaseResult(BaseModel):
    case_id: str
    predicted_evidence_ids: list[str]
    metrics: RetrievalMetrics


class RetrieverEvaluationResult(BaseModel):
    retriever_name: str
    cases: list[RetrievalCaseResult]
    mean_recall_at_5: float
    mean_precision_at_5: float
    mrr: float
    hit_rate_at_5: float


def validate_ground_truth(dataset: RetrievalEvaluationDataset, profile: CandidateProfile) -> None:
    profile_evidence_ids = {evidence.evidence_id for evidence in profile.evidence_items}
    for case in dataset.cases:
        unknown_ids = sorted(set(case.relevant_evidence_ids) - profile_evidence_ids)
        if unknown_ids:
            raise ValueError(f"Case {case.case_id} references unknown evidence ID {unknown_ids[0]}")


def calculate_metrics(
    relevant_evidence_ids: list[str], predicted_evidence_ids: list[str]
) -> RetrievalMetrics:
    relevant = set(relevant_evidence_ids)
    predictions = predicted_evidence_ids[:EVALUATION_TOP_K]
    hits = len(relevant & set(predictions))
    first_relevant_rank = next(
        (rank for rank, evidence_id in enumerate(predictions, start=1) if evidence_id in relevant),
        None,
    )
    return RetrievalMetrics(
        recall_at_5=hits / len(relevant),
        precision_at_5=hits / len(predictions) if predictions else 0.0,
        reciprocal_rank=1 / first_relevant_rank if first_relevant_rank is not None else 0.0,
        hit_at_5=int(hits > 0),
    )


def evaluate_retriever(
    name: str,
    retriever: RetrievalProvider,
    dataset: RetrievalEvaluationDataset,
    profile: CandidateProfile,
) -> RetrieverEvaluationResult:
    validate_ground_truth(dataset, profile)
    if not dataset.cases:
        raise ValueError("Evaluation dataset contains no manually labeled cases")
    case_results: list[RetrievalCaseResult] = []
    for case in dataset.cases:
        candidates = retriever.retrieve(case.requirement, profile, top_k=EVALUATION_TOP_K)
        predicted_ids = [candidate.evidence_id for candidate in candidates]
        case_results.append(
            RetrievalCaseResult(
                case_id=case.case_id,
                predicted_evidence_ids=predicted_ids,
                metrics=calculate_metrics(case.relevant_evidence_ids, predicted_ids),
            )
        )
    count = len(case_results)
    return RetrieverEvaluationResult(
        retriever_name=name,
        cases=case_results,
        mean_recall_at_5=sum(item.metrics.recall_at_5 for item in case_results) / count,
        mean_precision_at_5=sum(item.metrics.precision_at_5 for item in case_results) / count,
        mrr=sum(item.metrics.reciprocal_rank for item in case_results) / count,
        hit_rate_at_5=sum(item.metrics.hit_at_5 for item in case_results) / count,
    )
