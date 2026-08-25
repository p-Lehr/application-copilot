"""Load system-evaluation cases from JSON files."""

from __future__ import annotations

import json
from pathlib import Path

from application_agent.evaluation.models import SystemEvaluationCase


def load_system_evaluation_case(path: Path) -> SystemEvaluationCase:
    """Load and structurally validate one system-evaluation ground-truth file."""
    with path.open(encoding="utf-8") as input_file:
        data = json.load(input_file)
    return SystemEvaluationCase.model_validate(data)


def load_system_evaluation_cases(directory: Path) -> list[SystemEvaluationCase]:
    """Load all matching cases in deterministic case-ID order."""
    if not directory.exists():
        raise FileNotFoundError(f"System evaluation case directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"System evaluation case path is not a directory: {directory}")
    cases = [
        load_system_evaluation_case(path)
        for path in directory.glob("eval_job_*.json")
        if path.is_file()
    ]
    return sorted(cases, key=lambda case: case.case_id)
