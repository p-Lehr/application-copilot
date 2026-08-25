from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from application_agent.domain.models import CandidateProfile, JobRequirement
from application_agent.ports import RetrievalProvider

EVALUATION_TOP_K = 5


class GroundTruthRequirementReference(BaseModel):
    """Stable reference to one independently labeled system requirement."""

    system_case_id: str = Field(pattern=r"^eval_job_\d{3}$")
    requirement_label_id: str = Field(pattern=r"^gt_req_\d{3}$")


class RetrievalEvaluationCase(BaseModel):
    case_id: str = Field(min_length=1)
    ground_truth_requirement_ref: GroundTruthRequirementReference | None = None
    requirement: JobRequirement
    relevant_evidence_ids: list[str] = Field(default_factory=list)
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
    def dataset_is_consistent(self) -> RetrievalEvaluationDataset:
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("case_id must be unique")
        if self.evaluation_version.startswith("retrieval_v2"):
            references = [case.ground_truth_requirement_ref for case in self.cases]
            if any(reference is None for reference in references):
                raise ValueError(
                    "retrieval_v2 cases require ground_truth_requirement_ref"
                )
            reference_keys = [
                (reference.system_case_id, reference.requirement_label_id)
                for reference in references
                if reference is not None
            ]
            if len(reference_keys) != len(set(reference_keys)):
                raise ValueError("ground_truth_requirement_ref must be unique")
        return self


class RetrievalMetrics(BaseModel):
    recall_at_5: float = Field(ge=0, le=1)
    precision_at_5: float = Field(ge=0, le=1)
    reciprocal_rank: float = Field(ge=0, le=1)
    hit_at_5: int = Field(ge=0, le=1)
    missed_evidence: int = Field(ge=0, le=1)
    has_relevant_evidence: bool


class RetrievalCaseResult(BaseModel):
    case_id: str
    ground_truth_requirement_ref: GroundTruthRequirementReference | None = None
    relevant_evidence_ids: list[str]
    predicted_evidence_ids: list[str]
    metrics: RetrievalMetrics


class RetrieverEvaluationResult(BaseModel):
    retriever_name: str
    number_of_cases: int = Field(ge=0)
    number_of_cases_with_relevant_evidence: int = Field(ge=0)
    mean_recall_at_5: float = Field(ge=0, le=1)
    mean_precision_at_5: float = Field(ge=0, le=1)
    mrr: float = Field(ge=0, le=1)
    hit_rate_at_5: float = Field(ge=0, le=1)
    missed_evidence_rate: float = Field(ge=0, le=1)
    cases: list[RetrievalCaseResult]


class RetrievalEvaluationRun(BaseModel):
    evaluation_version: str
    top_k: int
    results: list[RetrieverEvaluationResult]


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
    has_relevant_evidence = bool(relevant)
    hit_at_5 = int(hits > 0)
    return RetrievalMetrics(
        recall_at_5=hits / len(relevant) if relevant else 0.0,
        precision_at_5=hits / len(predictions) if predictions else 0.0,
        reciprocal_rank=1 / first_relevant_rank if first_relevant_rank is not None else 0.0,
        hit_at_5=hit_at_5,
        missed_evidence=1 - hit_at_5 if has_relevant_evidence else 0,
        has_relevant_evidence=has_relevant_evidence,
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
                ground_truth_requirement_ref=case.ground_truth_requirement_ref,
                relevant_evidence_ids=case.relevant_evidence_ids,
                predicted_evidence_ids=predicted_ids,
                metrics=calculate_metrics(case.relevant_evidence_ids, predicted_ids),
            )
        )
    positive_results = [
        result for result in case_results if result.metrics.has_relevant_evidence
    ]
    positive_count = len(positive_results)

    def positive_mean(field: str) -> float:
        if not positive_results:
            return 0.0
        return sum(float(getattr(item.metrics, field)) for item in positive_results) / positive_count

    hit_rate = positive_mean("hit_at_5")
    return RetrieverEvaluationResult(
        retriever_name=name,
        number_of_cases=len(case_results),
        number_of_cases_with_relevant_evidence=positive_count,
        mean_recall_at_5=positive_mean("recall_at_5"),
        mean_precision_at_5=positive_mean("precision_at_5"),
        mrr=positive_mean("reciprocal_rank"),
        hit_rate_at_5=hit_rate,
        missed_evidence_rate=1 - hit_rate if positive_count else 0.0,
        cases=case_results,
    )


def save_evaluation_run(run: RetrievalEvaluationRun, path: Path) -> None:
    """Persist one deterministic, machine-readable evaluation result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(run.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
