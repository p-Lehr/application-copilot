"""Parser-independent diagnostics for system-evaluation ground truth."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from application_agent.evaluation.models import (
    ExpectedRequirement,
    LabelDecision,
    SystemEvaluationCase,
)

LONG_SOURCE_TEXT_WORD_THRESHOLD = 18
COMMA_LIST_THRESHOLD = 2
MIN_CANDIDATE_LINE_WORDS = 4

_BULLET_PATTERN = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_CONJUNCTION_PATTERN = re.compile(r"\b(?:und|sowie|and|as\s+well\s+as)\b", re.IGNORECASE)
_WORD_PATTERN = re.compile(r"\w+", re.UNICODE)


class AuditSeverity(StrEnum):
    INFO = "INFO"
    REVIEW = "REVIEW"
    ERROR = "ERROR"


class GroundTruthAuditFinding(BaseModel):
    severity: AuditSeverity
    check_type: str
    description: str
    label_ids: list[str] = Field(default_factory=list)
    source_text: str | None = None
    line_number: int | None = Field(default=None, ge=1)
    original_line_text: str | None = None


class SourceGranularity(BaseModel):
    source_text: str
    requirement_count: int = Field(ge=1)
    label_ids: list[str]


class GroundTruthCaseAudit(BaseModel):
    case_id: str
    ground_truth_requirement_count: int = Field(ge=0)
    unique_source_text_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    review_count: int = Field(ge=0)
    info_count: int = Field(ge=0)
    findings: list[GroundTruthAuditFinding]
    source_granularity: list[SourceGranularity]


class GroundTruthAuditReport(BaseModel):
    audit_id: str
    timestamp: datetime
    audited_case_ids: list[str]
    cases_audited: int = Field(ge=1)
    ground_truth_requirement_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    review_count: int = Field(ge=0)
    info_count: int = Field(ge=0)
    cases: list[GroundTruthCaseAudit]


def _normalize_text(text: str) -> str:
    return " ".join(_WORD_PATTERN.findall(text.casefold()))


def _word_count(text: str) -> int:
    return len(_WORD_PATTERN.findall(text))


def _group_by_source(
    requirements: list[ExpectedRequirement],
) -> dict[str, list[ExpectedRequirement]]:
    grouped: dict[str, list[ExpectedRequirement]] = defaultdict(list)
    for requirement in requirements:
        grouped[requirement.source_text].append(requirement)
    return dict(grouped)


def _source_provenance_findings(
    case: SystemEvaluationCase,
) -> list[GroundTruthAuditFinding]:
    findings: list[GroundTruthAuditFinding] = []
    for requirement in case.ground_truth.expected_requirements:
        if not requirement.source_text.strip():
            findings.append(
                GroundTruthAuditFinding(
                    severity=AuditSeverity.ERROR,
                    check_type="SOURCE_TEXT_EMPTY",
                    label_ids=[requirement.label_id],
                    source_text=requirement.source_text,
                    description="Requirement source_text is empty.",
                )
            )
        elif requirement.source_text not in case.raw_job_text:
            findings.append(
                GroundTruthAuditFinding(
                    severity=AuditSeverity.ERROR,
                    check_type="SOURCE_TEXT_NOT_IN_JOB_TEXT",
                    label_ids=[requirement.label_id],
                    source_text=requirement.source_text,
                    description="Requirement source_text does not occur verbatim in raw_job_text.",
                )
            )
    return findings


def _source_group_findings(
    grouped: dict[str, list[ExpectedRequirement]],
) -> tuple[list[GroundTruthAuditFinding], list[SourceGranularity]]:
    findings: list[GroundTruthAuditFinding] = []
    granularity: list[SourceGranularity] = []
    for source_text, requirements in grouped.items():
        label_ids = [requirement.label_id for requirement in requirements]
        granularity.append(
            SourceGranularity(
                source_text=source_text,
                requirement_count=len(requirements),
                label_ids=label_ids,
            )
        )
        findings.append(
            GroundTruthAuditFinding(
                severity=AuditSeverity.INFO,
                check_type="SOURCE_GRANULARITY",
                label_ids=label_ids,
                source_text=source_text,
                description=f"This source_text supports {len(requirements)} requirement(s).",
            )
        )
        if len(requirements) > 1:
            descriptions = [requirement.description for requirement in requirements]
            findings.append(
                GroundTruthAuditFinding(
                    severity=AuditSeverity.INFO,
                    check_type="SHARED_SOURCE_TEXT",
                    label_ids=label_ids,
                    source_text=source_text,
                    description=(
                        f"The same source_text is used by {len(requirements)} requirements: "
                        + " | ".join(descriptions)
                    ),
                )
            )
            scored_or_reviewed = [
                requirement
                for requirement in requirements
                if requirement.label_decision in (LabelDecision.SCORE, LabelDecision.REVIEW_ONLY)
            ]
            if len(scored_or_reviewed) > 1:
                missing_alignment = [
                    requirement.label_id
                    for requirement in scored_or_reviewed
                    if requirement.alignment_text is None
                ]
                if missing_alignment:
                    findings.append(
                        GroundTruthAuditFinding(
                            severity=AuditSeverity.ERROR,
                            check_type="MISSING_ATOMIC_ALIGNMENT_TEXT",
                            label_ids=missing_alignment,
                            source_text=source_text,
                            description=(
                                "Every SCORE/REVIEW_ONLY requirement in a shared source_text "
                                "group needs alignment_text for atomic evaluation."
                            ),
                        )
                    )
    return findings, granularity


def _span_review_findings(
    grouped: dict[str, list[ExpectedRequirement]],
) -> list[GroundTruthAuditFinding]:
    findings: list[GroundTruthAuditFinding] = []
    for source_text, requirements in grouped.items():
        reasons: list[str] = []
        word_count = _word_count(source_text)
        if word_count >= LONG_SOURCE_TEXT_WORD_THRESHOLD:
            reasons.append(f"word count {word_count} >= {LONG_SOURCE_TEXT_WORD_THRESHOLD}")
        comma_count = source_text.count(",")
        if comma_count >= COMMA_LIST_THRESHOLD:
            reasons.append(f"comma count {comma_count} >= {COMMA_LIST_THRESHOLD}")
        if _CONJUNCTION_PATTERN.search(source_text):
            reasons.append("contains a coordinating conjunction")
        if ";" in source_text:
            reasons.append("contains a semicolon")
        if reasons:
            findings.append(
                GroundTruthAuditFinding(
                    severity=AuditSeverity.REVIEW,
                    check_type="POTENTIALLY_COMPOSITE_SOURCE_TEXT",
                    label_ids=[requirement.label_id for requirement in requirements],
                    source_text=source_text,
                    description="Potentially broad/composite span: " + "; ".join(reasons) + ".",
                )
            )
    return findings


def _duplicate_findings(
    requirements: list[ExpectedRequirement],
) -> list[GroundTruthAuditFinding]:
    by_description: dict[str, list[ExpectedRequirement]] = defaultdict(list)
    for requirement in requirements:
        by_description[_normalize_text(requirement.description)].append(requirement)
    return [
        GroundTruthAuditFinding(
            severity=AuditSeverity.REVIEW,
            check_type="POSSIBLE_EXACT_REQUIREMENT_DUPLICATE",
            label_ids=[requirement.label_id for requirement in duplicates],
            description=(
                "Requirements have identical descriptions after case, punctuation, and "
                "whitespace normalization."
            ),
        )
        for normalized_description, duplicates in by_description.items()
        if normalized_description and len(duplicates) > 1
    ]


def _candidate_source_lines(raw_job_text: str) -> list[tuple[int, str, str]]:
    candidates: list[tuple[int, str, str]] = []
    for line_number, raw_line in enumerate(raw_job_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        is_bullet = _BULLET_PATTERN.match(line) is not None
        if is_bullet or _word_count(line) >= MIN_CANDIDATE_LINE_WORDS:
            candidates.append((line_number, raw_line, line))
    return candidates


def _uncovered_line_findings(
    case: SystemEvaluationCase,
    grouped: dict[str, list[ExpectedRequirement]],
) -> list[GroundTruthAuditFinding]:
    normalized_sources = [_normalize_text(source_text) for source_text in grouped]
    findings: list[GroundTruthAuditFinding] = []
    for line_number, original_line_text, line in _candidate_source_lines(case.raw_job_text):
        normalized_line = _normalize_text(_BULLET_PATTERN.sub("", line))
        is_covered = any(
            source in normalized_line or normalized_line in source
            for source in normalized_sources
            if source
        )
        if not is_covered:
            findings.append(
                GroundTruthAuditFinding(
                    severity=AuditSeverity.REVIEW,
                    check_type="POSSIBLY_UNCOVERED_SOURCE_LINE",
                    source_text=line,
                    line_number=line_number,
                    original_line_text=original_line_text,
                    description=(
                        "Requirement-like source line is not referenced by any ground-truth "
                        "requirement; manual review is needed."
                    ),
                )
            )
    return findings


def audit_system_evaluation_case(case: SystemEvaluationCase) -> GroundTruthCaseAudit:
    requirements = case.ground_truth.expected_requirements
    grouped = _group_by_source(requirements)
    group_findings, granularity = _source_group_findings(grouped)
    findings = [
        *_source_provenance_findings(case),
        *group_findings,
        *_span_review_findings(grouped),
        *_duplicate_findings(requirements),
        *_uncovered_line_findings(case, grouped),
    ]
    return GroundTruthCaseAudit(
        case_id=case.case_id,
        ground_truth_requirement_count=len(requirements),
        unique_source_text_count=len(grouped),
        error_count=sum(finding.severity is AuditSeverity.ERROR for finding in findings),
        review_count=sum(finding.severity is AuditSeverity.REVIEW for finding in findings),
        info_count=sum(finding.severity is AuditSeverity.INFO for finding in findings),
        findings=findings,
        source_granularity=granularity,
    )


def select_system_ground_truth_audit_cases(
    cases: list[SystemEvaluationCase],
    case_id: str | None,
) -> list[SystemEvaluationCase]:
    if case_id is None:
        return cases
    selected = [case for case in cases if case.case_id == case_id]
    if not selected:
        raise ValueError(f"Unknown system evaluation case_id: {case_id}")
    return selected


def audit_system_ground_truth(
    cases: list[SystemEvaluationCase],
    *,
    timestamp: datetime | None = None,
) -> GroundTruthAuditReport:
    if not cases:
        raise ValueError("Ground-truth audit requires at least one system evaluation case")
    audit_timestamp = timestamp or datetime.now(UTC)
    case_audits = [audit_system_evaluation_case(case) for case in cases]
    return GroundTruthAuditReport(
        audit_id=f"ground_truth_audit_{audit_timestamp.strftime('%Y%m%dT%H%M%S%fZ')}",
        timestamp=audit_timestamp,
        audited_case_ids=[case.case_id for case in cases],
        cases_audited=len(cases),
        ground_truth_requirement_count=sum(
            case.ground_truth_requirement_count for case in case_audits
        ),
        error_count=sum(case.error_count for case in case_audits),
        review_count=sum(case.review_count for case in case_audits),
        info_count=sum(case.info_count for case in case_audits),
        cases=case_audits,
    )


def save_ground_truth_audit_report(
    report: GroundTruthAuditReport,
    directory: Path,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / f"{report.audit_id}.json"
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return output_path
