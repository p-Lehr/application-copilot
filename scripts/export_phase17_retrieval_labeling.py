"""Export Phase-17 requirements for independent manual retrieval labeling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from application_agent.evaluation import load_system_evaluation_cases
from application_agent.retrieval.labeling import build_phase17_labeling_template

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES_DIRECTORY = PROJECT_ROOT / "data" / "evaluations" / "system" / "cases"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "evaluations" / "retrieval_v2_unlabeled.json"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Phase-17 requirements without running any retriever."
    )
    parser.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES_DIRECTORY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing output file.",
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    if arguments.output.exists() and not arguments.force:
        raise FileExistsError(
            f"Output already exists: {arguments.output}. Use --force to overwrite it."
        )
    dataset = build_phase17_labeling_template(load_system_evaluation_cases(arguments.cases_dir))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(dataset.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Unlabeled requirements: {len(dataset.cases)}")
    print(f"Saved: {arguments.output}")
    print("No retrieval results were generated or included.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
