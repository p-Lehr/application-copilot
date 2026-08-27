"""Evaluate the existing EvidenceMatcher against manually labeled Matching V1 cases."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

from application_agent.adapters.llm.ollama_provider import OllamaLLMProvider
from application_agent.config import Settings
from application_agent.domain.models import CandidateProfile
from application_agent.evidence_matcher import EvidenceMatcher
from application_agent.matching import (
    MatchingCandidateDataset,
    MatchingEvaluationDataset,
    build_oracle_candidates,
    evaluate_matching,
    save_matching_evaluation_run,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE_PATH = PROJECT_ROOT / "data" / "profiles" / "patrick_profile.json"
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "data" / "evaluations" / "matching_results"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    candidate_group = parser.add_mutually_exclusive_group(required=True)
    candidate_group.add_argument(
        "--candidate-source",
        choices=("oracle",),
        help="Use manually labeled relevant_evidence_ids without calling a retriever.",
    )
    candidate_group.add_argument("--candidates", type=Path)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    dataset = MatchingEvaluationDataset.model_validate_json(
        arguments.dataset.read_text(encoding="utf-8")
    )
    if arguments.candidate_source == "oracle":
        candidates = build_oracle_candidates(dataset)
    else:
        candidates = MatchingCandidateDataset.model_validate_json(
            arguments.candidates.read_text(encoding="utf-8")
        )
    profile = CandidateProfile.model_validate_json(arguments.profile.read_text(encoding="utf-8"))
    run = evaluate_matching(
        EvidenceMatcher(OllamaLLMProvider(Settings())), dataset, candidates, profile
    )
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output_path = arguments.output_dir / f"matching_v1_{timestamp}.json"
    save_matching_evaluation_run(run, output_path)
    print(f"candidate_source: {run.candidate_source}")
    print(f"candidate_configuration: {run.candidate_configuration}")
    print(f"evaluated_cases: {run.number_of_evaluated_cases}/{run.number_of_cases}")
    print(f"status_accuracy: {run.status_accuracy:.3f}")
    print(f"unsupported_match_rate: {run.unsupported_match_rate:.3f}")
    print(f"parse_errors: {run.number_of_parse_errors}")
    print(f"execution_errors: {run.number_of_execution_errors}")
    print(f"result_file: {output_path}")
    print("success: true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
