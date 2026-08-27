"""Export evaluation-only Oracle candidates from manually labeled Matching V1 cases."""

import argparse
import json
from pathlib import Path

from application_agent.matching import MatchingEvaluationDataset, build_oracle_candidates

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "evaluations" / "matching_v1_labeled.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "evaluations" / "matching_candidates_oracle.json"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output file.")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    if arguments.output.exists() and not arguments.force:
        raise FileExistsError(
            f"Output already exists: {arguments.output}. Use --force to overwrite it."
        )
    dataset = MatchingEvaluationDataset.model_validate_json(
        arguments.input.read_text(encoding="utf-8")
    )
    candidates = build_oracle_candidates(dataset)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(candidates.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Oracle candidate cases: {len(candidates.cases)}")
    print(f"Configuration: {candidates.configuration_name}")
    print(f"Candidate depth: {candidates.candidate_depth}")
    print(f"Saved: {arguments.output}")
    print("No retriever or matcher was executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
