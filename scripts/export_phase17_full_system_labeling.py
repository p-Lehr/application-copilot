"""Export Phase-17 system cases as a deliberately unlabeled full-system template."""

import argparse
from pathlib import Path

from application_agent.evaluation import (
    build_full_system_labeling_template,
    load_system_evaluation_cases,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "evaluations" / "system" / "cases"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "evaluations" / "system" / "full_system_v1_unlabeled.json"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output file.")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    if arguments.output.exists() and not arguments.force:
        raise FileExistsError(
            f"Output already exists: {arguments.output}. Use --force to overwrite it."
        )
    dataset = build_full_system_labeling_template(load_system_evaluation_cases(arguments.input_dir))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(dataset.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"Unlabeled full-system cases: {len(dataset.cases)}")
    print(f"Saved: {arguments.output}")
    print("No analysis was run; recommendation and hard-blocker labels remain null.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
