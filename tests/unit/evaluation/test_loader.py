import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from application_agent.evaluation import (
    SystemEvaluationCase,
    load_system_evaluation_case,
    load_system_evaluation_cases,
)


def _case_data(case_id: str = "eval_job_001") -> dict[str, Any]:
    source_text = "Three years of Python experience are required."
    return {
        "schema_version": "1.1",
        "case_id": case_id,
        "fit_bucket": "GOOD",
        "language": "en",
        "expected_title": "Python Developer",
        "expected_company": "Example Ltd",
        "source_name": "Example Jobs",
        "source_url": "https://example.test/job",
        "raw_job_text": f"Join our team. {source_text}",
        "ground_truth": {
            "expected_requirements": [
                {
                    "label_id": "gt_req_001",
                    "description": "Python experience",
                    "normalized_name": "Python",
                    "source_text": source_text,
                    "category": "TECHNOLOGY",
                    "obligation": "MUST",
                    "required_years": 3,
                    "mentioned_technologies": ["Python"],
                    "constraints": [],
                    "retrieval_relevant_evidence_ids": ["ev-1", "ev-2"],
                    "match_supporting_evidence_ids": ["ev-1"],
                    "expected_match_status": "VERIFIED",
                    "label_decision": "SCORE",
                    "label_notes": None,
                }
            ],
            "expected_recommendation": "APPLY",
            "expected_hard_blockers": [],
            "expected_unresolved_conditions": [],
            "known_candidate_gaps": [],
        },
        "notes": "Small fixture",
    }


def _write_case(directory: Path, data: dict[str, Any]) -> Path:
    path = directory / f"{data['case_id']}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_loads_valid_case(tmp_path: Path) -> None:
    case = load_system_evaluation_case(_write_case(tmp_path, _case_data()))

    assert isinstance(case, SystemEvaluationCase)
    assert case.case_id == "eval_job_001"
    assert case.ground_truth.expected_requirements[0].required_years == 3


def test_loads_multiple_cases_sorted_by_case_id(tmp_path: Path) -> None:
    _write_case(tmp_path, _case_data("eval_job_010"))
    _write_case(tmp_path, _case_data("eval_job_002"))

    cases = load_system_evaluation_cases(tmp_path)

    assert [case.case_id for case in cases] == ["eval_job_002", "eval_job_010"]


def test_rejects_invalid_case_id() -> None:
    data = _case_data("job_001")

    with pytest.raises(ValidationError, match="case_id"):
        SystemEvaluationCase.model_validate(data)


def test_rejects_duplicate_label_id() -> None:
    data = _case_data()
    requirements = data["ground_truth"]["expected_requirements"]
    requirements.append(requirements[0].copy())

    with pytest.raises(ValidationError, match="label_ids must be unique"):
        SystemEvaluationCase.model_validate(data)


@pytest.mark.parametrize(
    "ground_truth_field",
    [
        "expected_requirements",
        "expected_hard_blockers",
        "expected_unresolved_conditions",
    ],
)
def test_rejects_source_text_missing_from_raw_job_text(ground_truth_field: str) -> None:
    data = _case_data()
    if ground_truth_field == "expected_requirements":
        data["ground_truth"][ground_truth_field][0]["source_text"] = "Missing exact quote"
    elif ground_truth_field == "expected_hard_blockers":
        data["ground_truth"][ground_truth_field].append(
            {
                "blocker_type": "location",
                "source_text": "Missing exact quote",
                "reason": "Candidate location differs",
                "confirmed": True,
            }
        )
    else:
        data["ground_truth"][ground_truth_field].append(
            {
                "condition_type": "travel",
                "source_text": "Missing exact quote",
                "reason": "Travel availability is unknown",
            }
        )

    with pytest.raises(ValidationError, match="not contained verbatim"):
        SystemEvaluationCase.model_validate(data)


def test_rejects_supporting_evidence_outside_relevant_evidence() -> None:
    data = _case_data()
    requirement = data["ground_truth"]["expected_requirements"][0]
    requirement["match_supporting_evidence_ids"] = ["ev-3"]

    with pytest.raises(ValidationError, match="must be a subset"):
        SystemEvaluationCase.model_validate(data)


@pytest.mark.parametrize(
    "field",
    ["retrieval_relevant_evidence_ids", "match_supporting_evidence_ids"],
)
def test_rejects_duplicate_evidence_id(field: str) -> None:
    data = _case_data()
    requirement = data["ground_truth"]["expected_requirements"][0]
    requirement[field] = ["ev-1", "ev-1"]

    with pytest.raises(ValidationError, match="must not contain duplicates"):
        SystemEvaluationCase.model_validate(data)


def test_rejects_negative_required_years() -> None:
    data = _case_data()
    data["ground_truth"]["expected_requirements"][0]["required_years"] = -1

    with pytest.raises(ValidationError, match="required_years"):
        SystemEvaluationCase.model_validate(data)


def test_loader_propagates_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "eval_job_001.json"
    path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_system_evaluation_case(path)
