"""Export Retrieval V2 ground truth as an unlabeled Matching V1 template."""

import argparse
import json
from pathlib import Path

from application_agent.matching import build_matching_labeling_template
from application_agent.retrieval.evaluation import RetrievalEvaluationDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "evaluations" / "retrieval_v2_selected_50_labeled.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "evaluations" / "matching_v1_unlabeled.json"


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
    retrieval_dataset = RetrievalEvaluationDataset.model_validate_json(
        arguments.input.read_text(encoding="utf-8")
    )
    dataset = build_matching_labeling_template(retrieval_dataset)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(dataset.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Unlabeled matching cases: {len(dataset.cases)}")
    print(f"Saved: {arguments.output}")
    print("No matcher was executed; expected_match_status values remain null.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
