from datetime import UTC, datetime

import pytest

from application_agent.domain.enums import (
    Recommendation,
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.evaluation import (
    AuditSeverity,
    ExpectedRequirement,
    GroundTruthAuditFinding,
    LabelDecision,
    SystemEvaluationCase,
    SystemEvaluationGroundTruth,
    audit_system_evaluation_case,
    audit_system_ground_truth,
    select_system_ground_truth_audit_cases,
)


def _requirement(
    label_id: str,
    source_text: str,
    description: str,
    *,
    alignment_text: str | None = None,
) -> ExpectedRequirement:
    return ExpectedRequirement(
        label_id=label_id,
        description=description,
        normalized_name=description,
        source_text=source_text,
        alignment_text=alignment_text,
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        expected_match_status=VerificationStatus.VERIFIED,
        label_decision=LabelDecision.SCORE,
    )


def _case(
    raw_job_text: str,
    requirements: list[ExpectedRequirement],
    *,
    validate_provenance: bool = True,
) -> SystemEvaluationCase:
    values = {
        "schema_version": "1.1",
        "case_id": "eval_job_001",
        "fit_bucket": "GOOD",
        "language": "en",
        "expected_title": "Developer",
        "expected_company": "Example",
        "source_name": "fixture",
        "raw_job_text": raw_job_text,
        "ground_truth": SystemEvaluationGroundTruth(
            expected_requirements=requirements,
            expected_recommendation=Recommendation.APPLY,
        ),
    }
    if validate_provenance:
        return SystemEvaluationCase.model_validate(values)
    validation_values = dict(values)
    validation_values["raw_job_text"] = "\n".join(
        [raw_job_text, *(requirement.source_text for requirement in requirements)]
    )
    validated = SystemEvaluationCase.model_validate(validation_values)
    return validated.model_copy(update={"raw_job_text": raw_job_text})


def _findings(case: SystemEvaluationCase, check_type: str) -> list[GroundTruthAuditFinding]:
    return [
        finding
        for finding in audit_system_evaluation_case(case).findings
        if finding.check_type == check_type
    ]


def test_valid_source_text_has_no_provenance_error() -> None:
    source = "Python experience is required"
    case = _case(source, [_requirement("gt_req_001", source, "Python experience")])

    audit = audit_system_evaluation_case(case)

    assert not [finding for finding in audit.findings if finding.severity is AuditSeverity.ERROR]


def test_missing_source_text_produces_error() -> None:
    case = _case(
        "Python experience is required",
        [_requirement("gt_req_001", "AWS experience is required", "AWS experience")],
        validate_provenance=False,
    )

    findings = _findings(case, "SOURCE_TEXT_NOT_IN_JOB_TEXT")

    assert len(findings) == 1
    assert findings[0].severity is AuditSeverity.ERROR


def test_shared_source_text_produces_info_only() -> None:
    source = "Python and AWS experience are required"
    case = _case(
        source,
        [
            _requirement("gt_req_001", source, "Python experience"),
            _requirement("gt_req_002", source, "AWS experience"),
        ],
    )

    findings = _findings(case, "SHARED_SOURCE_TEXT")

    assert len(findings) == 1
    assert findings[0].severity is AuditSeverity.INFO
    assert findings[0].label_ids == ["gt_req_001", "gt_req_002"]
    missing = _findings(case, "MISSING_ATOMIC_ALIGNMENT_TEXT")
    assert len(missing) == 1
    assert missing[0].severity is AuditSeverity.ERROR


def test_shared_source_with_atomic_alignment_text_has_no_missing_alignment_error() -> None:
    source = "Python and AWS experience are required"
    case = _case(
        source,
        [
            _requirement("gt_req_001", source, "Python experience", alignment_text="Python"),
            _requirement("gt_req_002", source, "AWS experience", alignment_text="AWS"),
        ],
    )

    assert not _findings(case, "MISSING_ATOMIC_ALIGNMENT_TEXT")


def test_composite_or_long_span_produces_review() -> None:
    source = (
        "Design and build robust services, monitor production systems, improve delivery "
        "quality, coordinate stakeholders and document all operational decisions carefully"
    )
    case = _case(source, [_requirement("gt_req_001", source, "Build services")])

    findings = _findings(case, "POTENTIALLY_COMPOSITE_SOURCE_TEXT")

    assert len(findings) == 1
    assert findings[0].severity is AuditSeverity.REVIEW
    assert "word count" in findings[0].description
    assert "comma count" in findings[0].description


def test_obvious_normalized_requirement_duplicate_produces_review() -> None:
    first_source = "Python experience is required"
    second_source = "You must have practical Python knowledge"
    case = _case(
        f"{first_source}\n{second_source}",
        [
            _requirement("gt_req_001", first_source, "Python experience!"),
            _requirement("gt_req_002", second_source, "  PYTHON   EXPERIENCE "),
        ],
    )

    findings = _findings(case, "POSSIBLE_EXACT_REQUIREMENT_DUPLICATE")

    assert len(findings) == 1
    assert findings[0].label_ids == ["gt_req_001", "gt_req_002"]


def test_uncovered_bullet_is_marked_for_review() -> None:
    covered = "- Python experience is required"
    uncovered = "  - AWS deployment knowledge is required  "
    case = _case(
        f"Qualifications\n{covered}\n\n{uncovered}\nEnd",
        [_requirement("gt_req_001", covered, "Python experience")],
    )

    findings = _findings(case, "POSSIBLY_UNCOVERED_SOURCE_LINE")

    assert [finding.source_text for finding in findings] == [uncovered.strip()]
    assert findings[0].severity is AuditSeverity.REVIEW
    assert findings[0].line_number == 4
    assert findings[0].original_line_text == uncovered
    serialized = findings[0].model_dump(mode="json")
    assert serialized["line_number"] == 4
    assert serialized["original_line_text"] == uncovered


def test_covered_bullet_is_not_marked_as_missing() -> None:
    covered = "- Python experience is required"
    case = _case(covered, [_requirement("gt_req_001", covered, "Python experience")])

    assert not _findings(case, "POSSIBLY_UNCOVERED_SOURCE_LINE")


def test_other_findings_have_no_source_line_location() -> None:
    source = "Python and AWS experience are required"
    case = _case(source, [_requirement("gt_req_001", source, "Python experience")])

    granularity = _findings(case, "SOURCE_GRANULARITY")[0]

    assert granularity.line_number is None
    assert granularity.original_line_text is None


def test_unknown_case_id_is_rejected_and_report_aggregates() -> None:
    source = "Python experience is required"
    case = _case(source, [_requirement("gt_req_001", source, "Python experience")])

    assert select_system_ground_truth_audit_cases([case], None) == [case]
    with pytest.raises(ValueError, match=r"Unknown.*eval_job_999"):
        select_system_ground_truth_audit_cases([case], "eval_job_999")

    report = audit_system_ground_truth([case], timestamp=datetime(2026, 8, 24, 12, 0, tzinfo=UTC))
    assert report.audited_case_ids == ["eval_job_001"]
    assert report.cases_audited == 1
    assert report.ground_truth_requirement_count == 1
