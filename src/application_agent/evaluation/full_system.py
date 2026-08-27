"""Separate, read-only evaluation path for the production analysis workflow.

Metric definitions:

* Recommendation Accuracy is the fraction of successfully produced reports whose
  recommendation exactly equals the independent human label.
* Hard-Blocker Detection compares normalized ``(type, source text, confirmed)`` tuples and
  reports micro precision/recall/F1 plus per-case exact-set agreement.
* Unsupported Claim Rate is the fraction of positive requirement matches (VERIFIED,
  PARTIALLY_VERIFIED, INFERRED) whose evidence IDs are empty, whose predicted requirement
  cannot be aligned to a labeled requirement, or whose IDs are not a subset of the manually
  labeled supporting evidence IDs.
* Schema Validation Rate is the fraction of all cases that produce a ``JobFitReport`` which
  survives a JSON round-trip through the production Pydantic schema.
* Runtime is wall-clock seconds around one complete ``AnalyzeJobUseCase.analyze`` call.
* Model Calls per Analysis counts logical structured-LLM and embedding-provider invocations;
  internal transport retries are deliberately not counted separately.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel, Field, model_validator

from application_agent.domain.enums import Recommendation, VerificationStatus
from application_agent.domain.models import CandidateProfile, JobFitReport
from application_agent.domain.models.types import NonEmptyStr
from application_agent.evaluation.models import ExpectedHardBlocker, SystemEvaluationCase
from application_agent.evaluation.requirement_extraction import align_requirements
from application_agent.ports import EmbeddingProvider, LLMProvider

OutputT = TypeVar("OutputT", bound=BaseModel)
POSITIVE_STATUSES = frozenset(
    {
        VerificationStatus.VERIFIED,
        VerificationStatus.PARTIALLY_VERIFIED,
        VerificationStatus.INFERRED,
    }
)


class FullSystemEvaluationCase(BaseModel):
    """Human-owned system label; recommendation is never derived from lower-level labels."""

    case_id: NonEmptyStr
    source_case_id: NonEmptyStr
    job_text: NonEmptyStr
    expected_recommendation: Recommendation | None = None
    expected_hard_blockers: list[ExpectedHardBlocker] | None = None
    human_note: str | None = None

    @model_validator(mode="after")
    def note_is_not_blank(self) -> FullSystemEvaluationCase:
        if self.human_note is not None and not self.human_note.strip():
            raise ValueError("human_note must not be blank when provided")
        return self

    def require_labels(self) -> None:
        missing: list[str] = []
        if self.expected_recommendation is None:
            missing.append("expected_recommendation")
        if self.expected_hard_blockers is None:
            missing.append("expected_hard_blockers")
        if missing:
            raise ValueError(f"Case {self.case_id} is not manually labeled: {', '.join(missing)}")


class FullSystemEvaluationDataset(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    cases: list[FullSystemEvaluationCase]

    @model_validator(mode="after")
    def case_ids_are_unique(self) -> FullSystemEvaluationDataset:
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("case_id values must be unique")
        return self


class CountingLLMProvider(LLMProvider):
    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider
        self.calls = 0

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[OutputT],
    ) -> OutputT:
        self.calls += 1
        return self._provider.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            output_schema=output_schema,
        )


class CountingEmbeddingProvider(EmbeddingProvider):
    def __init__(self, provider: EmbeddingProvider) -> None:
        self._provider = provider
        self.calls = 0

    def embed(self, text: str) -> list[float]:
        self.calls += 1
        return self._provider.embed(text)


class AnalysisProtocol(Protocol):
    def analyze(
        self,
        *,
        job_text: str,
        profile: CandidateProfile,
        job_id: str = "parsed_job",
        source: str = "provided_text",
    ) -> JobFitReport: ...


class ModelCallCounterProtocol(Protocol):
    @property
    def calls(self) -> int: ...


class HardBlockerResult(BaseModel):
    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
    exact_match: bool


class UnsupportedClaim(BaseModel):
    requirement_id: NonEmptyStr
    evidence_ids: list[NonEmptyStr]
    reason: NonEmptyStr


class FullSystemError(BaseModel):
    error_type: NonEmptyStr
    message: str


class FullSystemCaseResult(BaseModel):
    case_id: NonEmptyStr
    source_case_id: NonEmptyStr
    expected_recommendation: Recommendation
    predicted_recommendation: Recommendation | None
    expected_hard_blockers: list[ExpectedHardBlocker]
    predicted_hard_blockers: list[ExpectedHardBlocker]
    recommendation_correct: bool
    hard_blocker_result: HardBlockerResult
    unsupported_claims: list[UnsupportedClaim]
    positive_claims: int = Field(ge=0)
    schema_valid: bool
    runtime_seconds: float = Field(ge=0)
    model_calls: int = Field(ge=0)
    error: FullSystemError | None = None


class FullSystemAggregate(BaseModel):
    number_of_cases: int = Field(ge=0)
    successful_cases: int = Field(ge=0)
    recommendation_accuracy: float = Field(ge=0, le=1)
    hard_blocker_precision: float = Field(ge=0, le=1)
    hard_blocker_recall: float = Field(ge=0, le=1)
    hard_blocker_f1: float = Field(ge=0, le=1)
    hard_blocker_exact_match_rate: float = Field(ge=0, le=1)
    unsupported_claim_rate: float = Field(ge=0, le=1)
    schema_validation_rate: float = Field(ge=0, le=1)
    total_runtime_seconds: float = Field(ge=0)
    mean_runtime_seconds: float = Field(ge=0)
    total_model_calls: int = Field(ge=0)
    mean_model_calls_per_analysis: float = Field(ge=0)


class FullSystemEvaluationRun(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    run_id: NonEmptyStr
    timestamp: datetime
    metric_definitions: dict[str, str]
    aggregate: FullSystemAggregate
    cases: list[FullSystemCaseResult]


class FullSystemEvaluationCheckpoint(BaseModel):
    """Completed case results tied to the exact manually labeled dataset."""

    schema_version: Literal["1.0"] = "1.0"
    dataset_fingerprint: str
    cases: list[FullSystemCaseResult]

    @model_validator(mode="after")
    def case_ids_are_unique(self) -> FullSystemEvaluationCheckpoint:
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Checkpoint case_id values must be unique")
        return self


METRIC_DEFINITIONS = {
    "recommendation_accuracy": "Exact recommendation matches / all cases.",
    "hard_blocker_detection": (
        "Micro precision, recall and F1 over normalized (type, source_text, confirmed) tuples; "
        "exact-match rate requires equal sets per case."
    ),
    "unsupported_claim_rate": (
        "Unsupported positive requirement matches / all positive requirement matches. A claim "
        "is unsupported when alignment fails, evidence is empty, or evidence is outside the "
        "manually labeled supporting IDs."
    ),
    "schema_validation_rate": "Valid JobFitReport JSON round-trips / all cases.",
    "runtime": "Wall-clock seconds for each complete analyze call.",
    "model_calls_per_analysis": (
        "Logical structured-LLM plus embedding calls / all analyses; retries are not separate."
    ),
}


def build_full_system_labeling_template(
    source_cases: list[SystemEvaluationCase],
) -> FullSystemEvaluationDataset:
    return FullSystemEvaluationDataset(
        cases=[
            FullSystemEvaluationCase(
                case_id=case.case_id,
                source_case_id=case.case_id,
                job_text=case.raw_job_text,
                expected_recommendation=None,
                expected_hard_blockers=None,
                human_note=None,
            )
            for case in source_cases
        ]
    )


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())


def _blocker_key(blocker: ExpectedHardBlocker) -> tuple[str, str, bool]:
    return (_normalized(blocker.blocker_type), _normalized(blocker.source_text), blocker.confirmed)


def _hard_blocker_result(
    expected: list[ExpectedHardBlocker], predicted: list[ExpectedHardBlocker]
) -> HardBlockerResult:
    expected_keys = {_blocker_key(item) for item in expected}
    predicted_keys = {_blocker_key(item) for item in predicted}
    tp = len(expected_keys & predicted_keys)
    fp = len(predicted_keys - expected_keys)
    fn = len(expected_keys - predicted_keys)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return HardBlockerResult(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        exact_match=expected_keys == predicted_keys,
    )


def _predicted_blockers(report: JobFitReport) -> list[ExpectedHardBlocker]:
    raw = report.metadata.get("hard_blockers", [])
    if not isinstance(raw, list):
        return []
    blockers: list[ExpectedHardBlocker] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        source = item.get("source_reference")
        if not isinstance(source, str) or not source.strip():
            continue
        blockers.append(
            ExpectedHardBlocker(
                blocker_type=str(item.get("blocker_type", "UNKNOWN")),
                source_text=source,
                reason=str(item.get("reason", "No reason supplied")),
                confirmed=bool(item.get("confirmed", False)),
            )
        )
    return blockers


def _unsupported_claims(
    report: JobFitReport, source_case: SystemEvaluationCase
) -> tuple[list[UnsupportedClaim], int]:
    expected = source_case.ground_truth.expected_requirements
    alignment = align_requirements(expected, report.job.parsed_requirements)
    expected_by_prediction = {
        item.predicted.requirement_id: item.expected for item in alignment.matches
    }
    unsupported: list[UnsupportedClaim] = []
    positive = 0
    for match in report.matches:
        if match.status not in POSITIVE_STATUSES:
            continue
        positive += 1
        labeled = expected_by_prediction.get(match.requirement_id)
        reason: str | None = None
        if labeled is None:
            reason = "Predicted requirement could not be aligned to system ground truth"
        elif not match.evidence_ids:
            reason = "Positive match has no evidence IDs"
        elif not set(match.evidence_ids).issubset(labeled.match_supporting_evidence_ids):
            reason = "Used evidence IDs are not all manually labeled as supporting"
        if reason is not None:
            unsupported.append(
                UnsupportedClaim(
                    requirement_id=match.requirement_id,
                    evidence_ids=list(match.evidence_ids),
                    reason=reason,
                )
            )
    return unsupported, positive


def _empty_blocker_result(expected: list[ExpectedHardBlocker]) -> HardBlockerResult:
    return _hard_blocker_result(expected, [])


def evaluate_full_system(
    dataset: FullSystemEvaluationDataset,
    source_cases: list[SystemEvaluationCase],
    analyzer: AnalysisProtocol,
    profile: CandidateProfile,
    model_counters: list[ModelCallCounterProtocol],
    *,
    timestamp: datetime | None = None,
    completed_results: Sequence[FullSystemCaseResult] = (),
    on_case_completed: Callable[[list[FullSystemCaseResult]], None] | None = None,
) -> FullSystemEvaluationRun:
    if not dataset.cases:
        raise ValueError("Full-system evaluation requires at least one case")
    source_by_id = {case.case_id: case for case in source_cases}
    expected_case_ids = [case.case_id for case in dataset.cases]
    completed_by_id = {result.case_id: result for result in completed_results}
    if len(completed_by_id) != len(completed_results):
        raise ValueError("Completed full-system case results contain duplicate case IDs")
    unknown_ids = set(completed_by_id) - set(expected_case_ids)
    if unknown_ids:
        raise ValueError(f"Completed results contain unknown case IDs: {sorted(unknown_ids)}")
    results: list[FullSystemCaseResult] = list(completed_results)
    for case in dataset.cases:
        case.require_labels()
        if case.case_id in completed_by_id:
            continue
        expected_recommendation = case.expected_recommendation
        expected_blockers = case.expected_hard_blockers
        assert expected_recommendation is not None
        assert expected_blockers is not None
        source_case = source_by_id.get(case.source_case_id)
        if source_case is None:
            raise ValueError(f"Unknown source_case_id: {case.source_case_id}")
        if case.job_text != source_case.raw_job_text:
            raise ValueError(f"Job text differs from source case {case.source_case_id}")
        calls_before = sum(counter.calls for counter in model_counters)
        started = perf_counter()
        try:
            report = analyzer.analyze(
                job_text=case.job_text,
                profile=profile,
                job_id=case.source_case_id,
                source=f"system-evaluation:{case.source_case_id}",
            )
            runtime = perf_counter() - started
            JobFitReport.model_validate_json(report.model_dump_json())
            blockers = _predicted_blockers(report)
            unsupported, positive = _unsupported_claims(report, source_case)
            result = FullSystemCaseResult(
                case_id=case.case_id,
                source_case_id=case.source_case_id,
                expected_recommendation=expected_recommendation,
                predicted_recommendation=report.recommendation,
                expected_hard_blockers=expected_blockers,
                predicted_hard_blockers=blockers,
                recommendation_correct=report.recommendation is expected_recommendation,
                hard_blocker_result=_hard_blocker_result(expected_blockers, blockers),
                unsupported_claims=unsupported,
                positive_claims=positive,
                schema_valid=True,
                runtime_seconds=runtime,
                model_calls=sum(counter.calls for counter in model_counters) - calls_before,
            )
        except Exception as error:  # evaluation must preserve a result for every failed case
            result = FullSystemCaseResult(
                case_id=case.case_id,
                source_case_id=case.source_case_id,
                expected_recommendation=expected_recommendation,
                predicted_recommendation=None,
                expected_hard_blockers=expected_blockers,
                predicted_hard_blockers=[],
                recommendation_correct=False,
                hard_blocker_result=_empty_blocker_result(expected_blockers),
                unsupported_claims=[],
                positive_claims=0,
                schema_valid=False,
                runtime_seconds=perf_counter() - started,
                model_calls=sum(counter.calls for counter in model_counters) - calls_before,
                error=FullSystemError(error_type=type(error).__name__, message=str(error)),
            )
        results.append(result)
        if on_case_completed is not None:
            on_case_completed(list(results))
    results_by_id = {result.case_id: result for result in results}
    results = [results_by_id[case_id] for case_id in expected_case_ids]
    run_timestamp = timestamp or datetime.now(UTC)
    return FullSystemEvaluationRun(
        run_id=f"full_system_v1_{run_timestamp.strftime('%Y%m%dT%H%M%S%fZ')}",
        timestamp=run_timestamp,
        metric_definitions=METRIC_DEFINITIONS,
        aggregate=_aggregate(results),
        cases=results,
    )


def _aggregate(results: list[FullSystemCaseResult]) -> FullSystemAggregate:
    count = len(results)
    tp = sum(item.hard_blocker_result.true_positives for item in results)
    fp = sum(item.hard_blocker_result.false_positives for item in results)
    fn = sum(item.hard_blocker_result.false_negatives for item in results)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    positive_claims = sum(item.positive_claims for item in results)
    runtime = sum(item.runtime_seconds for item in results)
    model_calls = sum(item.model_calls for item in results)
    return FullSystemAggregate(
        number_of_cases=count,
        successful_cases=sum(item.error is None for item in results),
        recommendation_accuracy=sum(item.recommendation_correct for item in results) / count,
        hard_blocker_precision=precision,
        hard_blocker_recall=recall,
        hard_blocker_f1=(
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ),
        hard_blocker_exact_match_rate=(
            sum(item.hard_blocker_result.exact_match for item in results) / count
        ),
        unsupported_claim_rate=(
            sum(len(item.unsupported_claims) for item in results) / positive_claims
            if positive_claims
            else 0.0
        ),
        schema_validation_rate=sum(item.schema_valid for item in results) / count,
        total_runtime_seconds=runtime,
        mean_runtime_seconds=runtime / count,
        total_model_calls=model_calls,
        mean_model_calls_per_analysis=model_calls / count,
    )


def save_full_system_evaluation_run(run: FullSystemEvaluationRun, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{run.run_id}.json"
    output.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return output


def full_system_dataset_fingerprint(dataset: FullSystemEvaluationDataset) -> str:
    """Return a stable fingerprint of all labels and case inputs, including their order."""

    canonical_json = dataset.model_dump_json()
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def save_full_system_checkpoint(
    dataset: FullSystemEvaluationDataset,
    results: Sequence[FullSystemCaseResult],
    path: Path,
) -> None:
    """Atomically persist completed cases so an interruption cannot corrupt prior work."""

    checkpoint = FullSystemEvaluationCheckpoint(
        dataset_fingerprint=full_system_dataset_fingerprint(dataset),
        cases=list(results),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(checkpoint.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def load_full_system_checkpoint(
    dataset: FullSystemEvaluationDataset, path: Path
) -> FullSystemEvaluationCheckpoint:
    checkpoint = FullSystemEvaluationCheckpoint.model_validate_json(
        path.read_text(encoding="utf-8")
    )
    expected_fingerprint = full_system_dataset_fingerprint(dataset)
    if checkpoint.dataset_fingerprint != expected_fingerprint:
        raise ValueError(
            "Checkpoint is incompatible with the current label dataset "
            "(dataset fingerprint differs)"
        )
    dataset_case_ids = {case.case_id for case in dataset.cases}
    checkpoint_case_ids = {case.case_id for case in checkpoint.cases}
    unknown_ids = checkpoint_case_ids - dataset_case_ids
    if unknown_ids:
        raise ValueError(f"Checkpoint contains unknown case IDs: {sorted(unknown_ids)}")
    return checkpoint
