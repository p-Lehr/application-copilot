"""Run the production requirement parser over system-evaluation cases."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from application_agent.domain.models import JobAdvertisement, JobRequirement
from application_agent.errors import InvalidStructuredOutputError
from application_agent.evaluation.models import (
    EvaluationFitBucket,
    EvaluationLanguage,
    LabelDecision,
    SystemEvaluationCase,
)
from application_agent.evaluation.requirement_extraction import (
    RequirementAlignmentResult,
    calculate_requirement_extraction_metrics,
)


class RequirementParserProtocol(Protocol):
    def parse(
        self,
        job_text: str,
        *,
        job_id: str = "parsed_job",
        source: str = "provided_text",
    ) -> JobAdvertisement: ...


class ParserErrorResult(BaseModel):
    error_type: str
    message: str
    diagnostics: dict[str, object] | None = None


class RequirementParserCaseResult(BaseModel):
    case_id: str
    fit_bucket: EvaluationFitBucket
    language: EvaluationLanguage
    score_ground_truth_count: int = Field(ge=0)
    review_only_count: int = Field(ge=0)
    exclude_count: int = Field(ge=0)
    failed_parse: bool
    predicted_requirement_count: int = Field(ge=0)
    true_positives: int | None = Field(default=None, ge=0)
    false_positives: int | None = Field(default=None, ge=0)
    false_negatives: int | None = Field(default=None, ge=0)
    alignment: RequirementAlignmentResult | None = None
    review_only_alignment: RequirementAlignmentResult | None = None
    precision: float | None = Field(default=None, ge=0.0, le=1.0)
    recall: float | None = Field(default=None, ge=0.0, le=1.0)
    f1: float | None = Field(default=None, ge=0.0, le=1.0)
    category_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    obligation_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    hallucinated_requirement_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    hallucinated_requirement_count: int | None = Field(default=None, ge=0)
    source_ground_truth_count: int | None = Field(default=None, ge=0)
    source_prediction_count: int | None = Field(default=None, ge=0)
    covered_ground_truth_source_count: int | None = Field(default=None, ge=0)
    covered_prediction_source_count: int | None = Field(default=None, ge=0)
    source_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    source_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    extracted_requirements: list[JobRequirement]
    parser_error: ParserErrorResult | None = None


class AggregateRequirementExtractionMetrics(BaseModel):
    precision: float | None = Field(default=None, ge=0.0, le=1.0)
    recall: float | None = Field(default=None, ge=0.0, le=1.0)
    f1: float | None = Field(default=None, ge=0.0, le=1.0)
    category_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    obligation_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    hallucinated_requirement_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    total_score_ground_truth_requirements: int = Field(ge=0)
    total_predicted_requirements: int = Field(ge=0)
    total_true_positives: int = Field(ge=0)
    total_false_positives: int = Field(ge=0)
    total_false_negatives: int = Field(ge=0)
    review_only_count: int = Field(ge=0)
    exclude_count: int = Field(ge=0)
    total_cases: int = Field(ge=0)
    successful_parse_cases: int = Field(ge=0)
    failed_parse_cases: int = Field(ge=0)
    parse_success_rate: float = Field(ge=0.0, le=1.0)
    total_source_ground_truth_count: int = Field(ge=0)
    total_source_prediction_count: int = Field(ge=0)
    total_covered_ground_truth_source_count: int = Field(ge=0)
    total_covered_prediction_source_count: int = Field(ge=0)
    source_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    source_precision: float | None = Field(default=None, ge=0.0, le=1.0)


class RequirementParserEvaluationRun(BaseModel):
    run_id: str
    timestamp: datetime
    number_of_cases: int = Field(gt=0)
    provider: str
    model: str | None = None
    temperature: float | None = None
    aggregate_metrics: AggregateRequirementExtractionMetrics
    cases: list[RequirementParserCaseResult]


def _safe_ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _evaluate_case(
    case: SystemEvaluationCase,
    parser: RequirementParserProtocol,
) -> RequirementParserCaseResult:
    try:
        job = parser.parse(
            case.raw_job_text,
            job_id=case.case_id,
            source=case.source_name,
        )
        predictions = job.parsed_requirements
    except Exception as error:  # The batch must retain every failed case in its result.
        diagnostics = error.diagnostics if isinstance(error, InvalidStructuredOutputError) else None
        expected = case.ground_truth.expected_requirements
        return RequirementParserCaseResult(
            case_id=case.case_id,
            fit_bucket=case.fit_bucket,
            language=case.language,
            score_ground_truth_count=sum(
                requirement.label_decision is LabelDecision.SCORE for requirement in expected
            ),
            review_only_count=sum(
                requirement.label_decision is LabelDecision.REVIEW_ONLY for requirement in expected
            ),
            exclude_count=sum(
                requirement.label_decision is LabelDecision.EXCLUDE for requirement in expected
            ),
            failed_parse=True,
            predicted_requirement_count=0,
            extracted_requirements=[],
            parser_error=ParserErrorResult(
                error_type=type(error).__name__,
                message=str(error),
                diagnostics=diagnostics,
            ),
        )

    metrics = calculate_requirement_extraction_metrics(
        case.ground_truth.expected_requirements,
        predictions,
        raw_job_text=case.raw_job_text,
    )
    true_positives = len(metrics.score_alignment.matches)
    source = metrics.score_alignment.source_coverage
    return RequirementParserCaseResult(
        case_id=case.case_id,
        fit_bucket=case.fit_bucket,
        language=case.language,
        score_ground_truth_count=metrics.score_ground_truth_count,
        review_only_count=metrics.review_only_ground_truth_count,
        exclude_count=metrics.excluded_ground_truth_count,
        failed_parse=False,
        predicted_requirement_count=len(predictions),
        true_positives=true_positives,
        false_positives=len(predictions) - true_positives,
        false_negatives=metrics.score_ground_truth_count - true_positives,
        alignment=metrics.score_alignment,
        review_only_alignment=metrics.review_only_alignment,
        precision=metrics.precision,
        recall=metrics.recall,
        f1=metrics.f1,
        category_accuracy=metrics.category_accuracy,
        obligation_accuracy=metrics.obligation_accuracy,
        hallucinated_requirement_rate=metrics.hallucinated_requirement_rate,
        hallucinated_requirement_count=metrics.hallucinated_requirement_count,
        source_ground_truth_count=source.source_ground_truth_count,
        source_prediction_count=source.source_prediction_count,
        covered_ground_truth_source_count=source.covered_ground_truth_source_count,
        covered_prediction_source_count=source.covered_prediction_source_count,
        source_recall=source.source_recall,
        source_precision=source.source_precision,
        extracted_requirements=predictions,
        parser_error=None,
    )


def _aggregate(
    case_results: list[RequirementParserCaseResult],
) -> AggregateRequirementExtractionMetrics:
    successful_results = [case for case in case_results if not case.failed_parse]
    total_true_positives = sum(
        case.true_positives for case in successful_results if case.true_positives is not None
    )
    total_false_positives = sum(
        case.false_positives for case in successful_results if case.false_positives is not None
    )
    total_false_negatives = sum(
        case.false_negatives for case in successful_results if case.false_negatives is not None
    )
    total_predictions = sum(case.predicted_requirement_count for case in successful_results)
    precision = _safe_ratio(total_true_positives, total_true_positives + total_false_positives)
    recall = _safe_ratio(total_true_positives, total_true_positives + total_false_negatives)
    f1 = _safe_ratio(
        2 * total_true_positives,
        2 * total_true_positives + total_false_positives + total_false_negatives,
    )

    category_correct = sum(
        match.expected.category is match.predicted.category
        for case in successful_results
        if case.alignment is not None
        for match in case.alignment.matches
    )
    obligation_correct = sum(
        match.expected.obligation is match.predicted.obligation
        for case in successful_results
        if case.alignment is not None
        for match in case.alignment.matches
    )
    hallucination_counts = [case.hallucinated_requirement_count for case in successful_results]
    hallucinated_rate = (
        _safe_ratio(
            sum(count for count in hallucination_counts if count is not None), total_predictions
        )
        if successful_results and all(count is not None for count in hallucination_counts)
        else None
    )
    has_successful_parse = bool(successful_results)
    failed_parse_cases = len(case_results) - len(successful_results)
    total_source_ground_truth = sum(
        case.source_ground_truth_count or 0 for case in successful_results
    )
    total_source_predictions = sum(case.source_prediction_count or 0 for case in successful_results)
    total_covered_ground_truth_sources = sum(
        case.covered_ground_truth_source_count or 0 for case in successful_results
    )
    total_covered_prediction_sources = sum(
        case.covered_prediction_source_count or 0 for case in successful_results
    )
    return AggregateRequirementExtractionMetrics(
        precision=precision if has_successful_parse else None,
        recall=recall if has_successful_parse else None,
        f1=f1 if has_successful_parse else None,
        category_accuracy=(
            _safe_ratio(category_correct, total_true_positives) if has_successful_parse else None
        ),
        obligation_accuracy=(
            _safe_ratio(obligation_correct, total_true_positives) if has_successful_parse else None
        ),
        hallucinated_requirement_rate=hallucinated_rate,
        total_score_ground_truth_requirements=sum(
            case.score_ground_truth_count for case in successful_results
        ),
        total_predicted_requirements=total_predictions,
        total_true_positives=total_true_positives,
        total_false_positives=total_false_positives,
        total_false_negatives=total_false_negatives,
        review_only_count=sum(case.review_only_count for case in successful_results),
        exclude_count=sum(case.exclude_count for case in successful_results),
        total_cases=len(case_results),
        successful_parse_cases=len(successful_results),
        failed_parse_cases=failed_parse_cases,
        parse_success_rate=_safe_ratio(len(successful_results), len(case_results)),
        total_source_ground_truth_count=total_source_ground_truth,
        total_source_prediction_count=total_source_predictions,
        total_covered_ground_truth_source_count=total_covered_ground_truth_sources,
        total_covered_prediction_source_count=total_covered_prediction_sources,
        source_recall=(
            _safe_ratio(total_covered_ground_truth_sources, total_source_ground_truth)
            if has_successful_parse
            else None
        ),
        source_precision=(
            _safe_ratio(total_covered_prediction_sources, total_source_predictions)
            if has_successful_parse
            else None
        ),
    )


def run_requirement_parser_evaluation(
    cases: list[SystemEvaluationCase],
    parser: RequirementParserProtocol,
    *,
    provider: str,
    model: str | None,
    temperature: float | None,
    timestamp: datetime | None = None,
) -> RequirementParserEvaluationRun:
    if not cases:
        raise ValueError("Requirement parser evaluation requires at least one case")
    run_timestamp = timestamp or datetime.now(UTC)
    case_results = [_evaluate_case(case, parser) for case in cases]
    return RequirementParserEvaluationRun(
        run_id=f"requirement_parser_{run_timestamp.strftime('%Y%m%dT%H%M%S%fZ')}",
        timestamp=run_timestamp,
        number_of_cases=len(cases),
        provider=provider,
        model=model,
        temperature=temperature,
        aggregate_metrics=_aggregate(case_results),
        cases=case_results,
    )


def select_system_evaluation_cases(
    cases: list[SystemEvaluationCase],
    case_id: str | None,
) -> list[SystemEvaluationCase]:
    if case_id is None:
        return cases
    selected = [case for case in cases if case.case_id == case_id]
    if not selected:
        raise ValueError(f"Unknown system evaluation case_id: {case_id}")
    return selected


def save_requirement_parser_evaluation_run(
    run: RequirementParserEvaluationRun,
    directory: Path,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / f"{run.run_id}.json"
    output_path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    return output_path
