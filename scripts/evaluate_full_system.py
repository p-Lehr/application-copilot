"""Evaluate the unchanged production analysis path against manual system labels."""

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from application_agent.adapters.embedding import OllamaEmbeddingProvider
from application_agent.adapters.llm.ollama_provider import OllamaLLMProvider
from application_agent.adapters.persistence.database import (
    create_db_engine,
    create_session_factory,
)
from application_agent.adapters.retrieval import (
    HybridEvidenceRetriever,
    KeywordEvidenceRetriever,
    PgVectorEvidenceRetriever,
)
from application_agent.application import AnalyzeJobUseCase
from application_agent.claim_validator import ClaimValidator
from application_agent.config import Settings
from application_agent.domain.models import CandidateProfile
from application_agent.evaluation import (
    CountingEmbeddingProvider,
    CountingLLMProvider,
    FullSystemEvaluationDataset,
    evaluate_full_system,
    load_full_system_checkpoint,
    load_system_evaluation_cases,
    save_full_system_checkpoint,
    save_full_system_evaluation_run,
)
from application_agent.evidence_matcher import EvidenceMatcher
from application_agent.hard_blockers import HardBlockerEvaluator
from application_agent.recommendation_service import RecommendationService
from application_agent.requirement_embedding_text import (
    RequirementEmbeddingTextBuilder,
)
from application_agent.requirement_parser import RequirementParser
from application_agent.scoring import FitScorer

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CASES = PROJECT_ROOT / "data" / "evaluations" / "system" / "cases"

DEFAULT_LABELS = PROJECT_ROOT / "data" / "evaluations" / "system" / "full_system_v1_labeled.json"

DEFAULT_RESULTS = PROJECT_ROOT / "data" / "evaluations" / "system" / "full_system_results"

CHECKPOINT_FILENAME = "full_system_checkpoint.json"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS,
    )
    parser.add_argument(
        "--source-cases",
        type=Path,
        default=DEFAULT_CASES,
    )
    parser.add_argument(
        "--profile",
        type=Path,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESULTS,
    )
    parser.add_argument(
        "--case-id",
        type=str,
        help="Run only one evaluation case, e.g. eval_job_001",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume completed cases from the checkpoint",
    )

    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    settings = Settings()

    if not settings.database_url:
        print(
            "Full-system evaluation requires DATABASE_URL for production hybrid retrieval.",
            file=sys.stderr,
        )
        return 1

    profile_path = arguments.profile or settings.candidate_profile_path

    try:
        dataset = FullSystemEvaluationDataset.model_validate_json(
            arguments.labels.read_text(encoding="utf-8")
        )

        for case in dataset.cases:
            case.require_labels()

        # Optional single-case execution.
        if arguments.case_id:
            selected_cases = [case for case in dataset.cases if case.case_id == arguments.case_id]

            if not selected_cases:
                available_case_ids = ", ".join(case.case_id for case in dataset.cases)
                print(
                    f"Unknown case ID: {arguments.case_id}\nAvailable cases: {available_case_ids}",
                    file=sys.stderr,
                )
                return 1

            dataset = dataset.model_copy(update={"cases": selected_cases})

        # Keep single-case checkpoints separate from the normal
        # full-system checkpoint.
        if arguments.case_id:
            checkpoint_path = (
                arguments.output_dir / f"full_system_checkpoint_{arguments.case_id}.json"
            )
        else:
            checkpoint_path = arguments.output_dir / CHECKPOINT_FILENAME

        completed_results = []

        if arguments.resume:
            checkpoint = load_full_system_checkpoint(
                dataset,
                checkpoint_path,
            )
            completed_results = checkpoint.cases
        else:
            save_full_system_checkpoint(
                dataset,
                [],
                checkpoint_path,
            )

        source_cases = load_system_evaluation_cases(arguments.source_cases)

        profile = CandidateProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))

        llm = CountingLLMProvider(OllamaLLMProvider(settings))

        embedding = CountingEmbeddingProvider(OllamaEmbeddingProvider(settings))

        engine = create_db_engine(settings.database_url)
        factory = create_session_factory(engine)

        retriever = HybridEvidenceRetriever(
            KeywordEvidenceRetriever(),
            PgVectorEvidenceRetriever(
                embedding_provider=embedding,
                session_factory=factory,
                text_builder=RequirementEmbeddingTextBuilder(),
                model_name=settings.ollama_embedding_model,
            ),
        )

        analyzer = AnalyzeJobUseCase(
            requirement_parser=RequirementParser(
                llm,
                batch_size=settings.requirement_parser_batch_size,
            ),
            retrieval_provider=retriever,
            evidence_matcher=EvidenceMatcher(llm),
            claim_validator=ClaimValidator(),
            fit_scorer=FitScorer(),
            hard_blocker_evaluator=HardBlockerEvaluator(),
            recommendation_service=RecommendationService(),
        )

        run = evaluate_full_system(
            dataset,
            source_cases,
            analyzer,
            profile,
            [llm, embedding],
            completed_results=completed_results,
            on_case_completed=lambda results: save_full_system_checkpoint(
                dataset,
                results,
                checkpoint_path,
            ),
        )

        save_full_system_checkpoint(
            dataset,
            run.cases,
            checkpoint_path,
        )

        output = save_full_system_evaluation_run(
            run,
            arguments.output_dir,
        )

    except (
        OSError,
        UnicodeError,
        ValidationError,
        ValueError,
    ) as error:
        print(
            f"Full-system evaluation aborted: {error}",
            file=sys.stderr,
        )
        return 1

    print(f"Cases: {run.aggregate.number_of_cases}")
    print(f"Recommendation accuracy: {run.aggregate.recommendation_accuracy:.3f}")
    print(f"Hard-blocker F1: {run.aggregate.hard_blocker_f1:.3f}")
    print(f"Unsupported claim rate: {run.aggregate.unsupported_claim_rate:.3f}")
    print(f"Schema validation rate: {run.aggregate.schema_validation_rate:.3f}")
    print(f"Mean runtime seconds: {run.aggregate.mean_runtime_seconds:.3f}")
    print(f"Mean model calls: {run.aggregate.mean_model_calls_per_analysis:.3f}")
    print(f"Saved: {output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
