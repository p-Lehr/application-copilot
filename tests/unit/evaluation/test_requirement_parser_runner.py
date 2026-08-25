from datetime import UTC, datetime
from pathlib import Path

import pytest

from application_agent.domain.enums import (
    Recommendation,
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import JobAdvertisement, JobRequirement
from application_agent.errors import InvalidStructuredOutputError
from application_agent.evaluation import (
    EvaluationFitBucket,
    EvaluationLanguage,
    ExpectedRequirement,
    LabelDecision,
    RequirementParserEvaluationRun,
    SystemEvaluationCase,
    SystemEvaluationGroundTruth,
    load_system_evaluation_cases,
    run_requirement_parser_evaluation,
    select_system_evaluation_cases,
)


def _expected(
    label_id: str,
    text: str,
    *,
    decision: LabelDecision = LabelDecision.SCORE,
    category: RequirementCategory = RequirementCategory.TECHNOLOGY,
    obligation: RequirementObligation = RequirementObligation.MUST,
) -> ExpectedRequirement:
    return ExpectedRequirement(
        label_id=label_id,
        description=text,
        normalized_name=text,
        source_text=text,
        category=category,
        obligation=obligation,
        expected_match_status=VerificationStatus.VERIFIED,
        label_decision=decision,
    )


def _predicted(
    requirement_id: str,
    text: str,
    *,
    category: RequirementCategory = RequirementCategory.TECHNOLOGY,
    obligation: RequirementObligation = RequirementObligation.MUST,
) -> JobRequirement:
    return JobRequirement(
        requirement_id=requirement_id,
        description=text,
        normalized_name=text,
        source_text=text,
        category=category,
        obligation=obligation,
        importance=1.0,
    )


def _case(case_id: str, expected: list[ExpectedRequirement]) -> SystemEvaluationCase:
    raw_text = "\n".join(requirement.source_text for requirement in expected)
    return SystemEvaluationCase(
        schema_version="1.1",
        case_id=case_id,
        fit_bucket=EvaluationFitBucket.GOOD,
        language=EvaluationLanguage.EN,
        expected_title="Developer",
        expected_company="Example",
        source_name="fixture",
        raw_job_text=raw_text,
        ground_truth=SystemEvaluationGroundTruth(
            expected_requirements=expected,
            expected_recommendation=Recommendation.APPLY,
        ),
    )


class StubParser:
    def __init__(self, outputs: dict[str, list[JobRequirement] | Exception]) -> None:
        self.outputs = outputs

    def parse(
        self,
        job_text: str,
        *,
        job_id: str = "parsed_job",
        source: str = "provided_text",
    ) -> JobAdvertisement:
        output = self.outputs[job_id]
        if isinstance(output, Exception):
            raise output
        return JobAdvertisement(
            job_id=job_id,
            title="Developer",
            company="Example",
            raw_text=job_text,
            source=source,
            parsed_requirements=output,
        )


def _run(
    cases: list[SystemEvaluationCase],
    outputs: dict[str, list[JobRequirement] | Exception],
) -> RequirementParserEvaluationRun:
    return run_requirement_parser_evaluation(
        cases,
        StubParser(outputs),
        provider="test-provider",
        model="test-model",
        temperature=0.0,
        timestamp=datetime(2026, 8, 24, 12, 0, tzinfo=UTC),
    )


def test_aggregates_global_counts_instead_of_averaging_case_metrics() -> None:
    case_one = _case("eval_job_001", [_expected("gt_req_001", "Python")])
    case_two = _case(
        "eval_job_002",
        [
            _expected("gt_req_001", "AWS"),
            _expected("gt_req_002", "Kubernetes"),
            _expected("gt_req_003", "Terraform"),
        ],
    )
    run = _run(
        [case_one, case_two],
        {
            "eval_job_001": [_predicted("req_001", "Python")],
            "eval_job_002": [
                _predicted(
                    "req_001",
                    "AWS",
                    category=RequirementCategory.DOMAIN_KNOWLEDGE,
                ),
                _predicted("req_002", "Unrelated office work"),
                _predicted("req_003", "Unrelated sales work"),
            ],
        },
    )

    aggregate = run.aggregate_metrics
    assert aggregate.total_true_positives == 2
    assert aggregate.total_false_positives == 2
    assert aggregate.total_false_negatives == 2
    assert aggregate.precision == 0.5
    assert aggregate.recall == 0.5
    assert aggregate.f1 == 0.5
    case_precisions = [case.precision for case in run.cases]
    assert all(value is not None for value in case_precisions)
    assert aggregate.precision != pytest.approx(
        sum(value for value in case_precisions if value is not None) / len(run.cases)
    )
    assert aggregate.category_accuracy == 0.5
    assert aggregate.obligation_accuracy == 1.0
    assert aggregate.total_cases == 2
    assert aggregate.successful_parse_cases == 2
    assert aggregate.failed_parse_cases == 0
    assert aggregate.parse_success_rate == 1.0
    assert aggregate.total_source_ground_truth_count == 4
    assert aggregate.total_source_prediction_count == 4
    assert aggregate.total_covered_ground_truth_source_count == 2
    assert aggregate.total_covered_prediction_source_count == 2
    assert aggregate.source_recall == 0.5
    assert aggregate.source_precision == 0.5


def test_aggregates_review_only_and_exclude_without_scoring_them() -> None:
    case = _case(
        "eval_job_001",
        [
            _expected("gt_req_001", "Python"),
            _expected("gt_req_002", "Workshops", decision=LabelDecision.REVIEW_ONLY),
            _expected("gt_req_003", "Marketing", decision=LabelDecision.EXCLUDE),
        ],
    )

    run = _run(
        [case],
        {
            "eval_job_001": [
                _predicted("req_001", "Python"),
                _predicted("req_002", "Workshops"),
            ]
        },
    )

    aggregate = run.aggregate_metrics
    assert aggregate.total_score_ground_truth_requirements == 1
    assert aggregate.total_true_positives == 1
    assert aggregate.total_false_positives == 1
    assert aggregate.review_only_count == 1
    assert aggregate.exclude_count == 1
    review_alignment = run.cases[0].review_only_alignment
    assert review_alignment is not None
    assert len(review_alignment.matches) == 1


def test_parser_error_is_documented_but_excluded_from_extraction_metrics() -> None:
    case = _case("eval_job_001", [_expected("gt_req_001", "Python")])

    run = _run([case], {"eval_job_001": RuntimeError("local model failed")})

    result = run.cases[0]
    assert result.parser_error is not None
    assert result.parser_error.error_type == "RuntimeError"
    assert result.parser_error.message == "local model failed"
    assert result.failed_parse is True
    assert result.extracted_requirements == []
    assert result.alignment is None
    assert result.true_positives is None
    assert result.false_positives is None
    assert result.false_negatives is None
    assert result.precision is None
    assert result.recall is None
    assert result.f1 is None
    assert result.category_accuracy is None
    assert result.obligation_accuracy is None
    assert result.hallucinated_requirement_rate is None
    aggregate = run.aggregate_metrics
    assert aggregate.total_true_positives == 0
    assert aggregate.total_false_positives == 0
    assert aggregate.total_false_negatives == 0
    assert aggregate.precision is None
    assert aggregate.recall is None
    assert aggregate.f1 is None
    assert aggregate.total_cases == 1
    assert aggregate.successful_parse_cases == 0
    assert aggregate.failed_parse_cases == 1
    assert aggregate.parse_success_rate == 0.0


def test_structured_output_diagnostics_are_recorded_safely() -> None:
    case = _case("eval_job_001", [_expected("gt_req_001", "Python")])
    error = InvalidStructuredOutputError(
        "schema mismatch",
        diagnostics={
            "validation_errors": [
                {"type": "missing", "loc": ["requirements"], "msg": "Field required"}
            ],
            "done_reason": "stop",
            "response_text_length": 42,
            "response_appears_incomplete": False,
        },
    )

    run = _run([case], {"eval_job_001": error})

    parser_error = run.cases[0].parser_error
    assert parser_error is not None
    assert parser_error.diagnostics == error.diagnostics


def test_failed_parse_is_excluded_from_successful_case_aggregates() -> None:
    successful = _case("eval_job_001", [_expected("gt_req_001", "Python")])
    failed = _case("eval_job_002", [_expected("gt_req_001", "AWS")])

    run = _run(
        [successful, failed],
        {
            "eval_job_001": [_predicted("req_001", "Python")],
            "eval_job_002": RuntimeError("failed"),
        },
    )

    aggregate = run.aggregate_metrics
    assert aggregate.total_cases == 2
    assert aggregate.successful_parse_cases == 1
    assert aggregate.failed_parse_cases == 1
    assert aggregate.parse_success_rate == 0.5
    assert aggregate.total_score_ground_truth_requirements == 1
    assert aggregate.total_true_positives == 1
    assert aggregate.total_false_negatives == 0
    assert aggregate.precision == 1.0
    assert aggregate.recall == 1.0


def test_case_selection_keeps_all_or_selects_one_and_rejects_unknown() -> None:
    cases = [
        _case("eval_job_001", [_expected("gt_req_001", "Python")]),
        _case("eval_job_002", [_expected("gt_req_001", "AWS")]),
    ]

    assert select_system_evaluation_cases(cases, None) == cases
    assert [case.case_id for case in select_system_evaluation_cases(cases, "eval_job_002")] == [
        "eval_job_002"
    ]
    with pytest.raises(ValueError, match=r"Unknown.*eval_job_999"):
        select_system_evaluation_cases(cases, "eval_job_999")


def test_empty_and_missing_cases_fail_clearly(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one case"):
        _run([], {})
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_system_evaluation_cases(tmp_path / "missing")
