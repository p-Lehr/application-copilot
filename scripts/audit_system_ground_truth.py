"""Audit system-evaluation ground truth without invoking the requirement parser."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from application_agent.evaluation import (
    audit_system_ground_truth,
    load_system_evaluation_cases,
    save_ground_truth_audit_report,
    select_system_ground_truth_audit_cases,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASES_DIRECTORY = PROJECT_ROOT / "data" / "evaluations" / "system" / "cases"
RESULTS_DIRECTORY = PROJECT_ROOT / "data" / "evaluations" / "system" / "results"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run deterministic diagnostics over system-evaluation ground truth."
    )
    parser.add_argument("--case-id", help="Audit only one case, for example eval_job_012.")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    try:
        cases = select_system_ground_truth_audit_cases(
            load_system_evaluation_cases(CASES_DIRECTORY),
            arguments.case_id,
        )
        report = audit_system_ground_truth(cases)
        output_path = save_ground_truth_audit_report(report, RESULTS_DIRECTORY)
    except (OSError, UnicodeError, ValueError) as error:
        print(f"Ground-Truth-Audit fehlgeschlagen: {error}", file=sys.stderr)
        return 1

    for case in report.cases:
        print(f"\nCase: {case.case_id}")
        print(f"Ground-Truth requirements: {case.ground_truth_requirement_count}")
        print(f"Unique source texts: {case.unique_source_text_count}")
        print(f"ERROR: {case.error_count}")
        print(f"REVIEW: {case.review_count}")
        print(f"INFO: {case.info_count}")
        print("Granularity:")
        for item in case.source_granularity:
            print(f"  {item.source_text} -> {item.requirement_count} requirement(s)")
        print("Findings:")
        for finding in case.findings:
            affected = ", ".join(finding.label_ids) if finding.label_ids else "source line"
            line_details = ""
            if finding.check_type == "POSSIBLY_UNCOVERED_SOURCE_LINE":
                line_details = f" [line {finding.line_number}: {finding.original_line_text}]"
            print(
                f"  [{finding.severity}] {finding.check_type} ({affected}): "
                f"{finding.description}{line_details}"
            )

    print("\nOverall:")
    print(f"Cases audited: {report.cases_audited}")
    print(f"Ground-truth requirements: {report.ground_truth_requirement_count}")
    print(f"ERROR findings: {report.error_count}")
    print(f"REVIEW findings: {report.review_count}")
    print(f"INFO findings: {report.info_count}")
    print(f"JSON report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
