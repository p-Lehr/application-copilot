"""Compare evaluation-only weighted RRF variants on a labeled retrieval dataset."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

from application_agent.adapters.embedding import OllamaEmbeddingProvider
from application_agent.adapters.persistence import PostgreSQLProfileRepository
from application_agent.adapters.persistence.database import create_db_engine, create_session_factory
from application_agent.adapters.retrieval import KeywordEvidenceRetriever, PgVectorEvidenceRetriever
from application_agent.adapters.retrieval.hybrid import RRF_K
from application_agent.config import Settings
from application_agent.domain.models import CandidateProfile
from application_agent.requirement_embedding_text import RequirementEmbeddingTextBuilder
from application_agent.retrieval.evaluation import (
    RetrievalEvaluationDataset,
    WeightedRrfExperimentRun,
    WeightedRrfVariantResult,
    evaluate_rankings,
    save_weighted_rrf_experiment,
    validate_ground_truth,
)
from application_agent.retrieval.weighted_rrf import weighted_rrf_fuse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = PROJECT_ROOT / "data" / "profiles" / "patrick_profile.json"
EVALUATION_PATH = PROJECT_ROOT / "data" / "evaluations" / "retrieval_v2_selected_50_labeled.json"
RESULTS_DIRECTORY = PROJECT_ROOT / "data" / "evaluations" / "retrieval_results"
CANDIDATE_DEPTH = 10
WEIGHTED_VARIANTS = ((1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0))


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=EVALUATION_PATH)
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIRECTORY)
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    profile_from_file = CandidateProfile.model_validate_json(
        arguments.profile.read_text(encoding="utf-8")
    )
    dataset = RetrievalEvaluationDataset.model_validate_json(
        arguments.dataset.read_text(encoding="utf-8")
    )
    validate_ground_truth(dataset, profile_from_file)

    settings = Settings()
    if settings.database_url is None:
        print("success: false (DATABASE_URL is not configured)")
        return 1
    engine = create_db_engine(settings.database_url)
    factory = create_session_factory(engine)
    try:
        profile = PostgreSQLProfileRepository(factory).get_by_profile_id(
            profile_from_file.profile_id
        )
        if profile is None:
            print("success: false (evaluation profile is not persisted)")
            return 1
        validate_ground_truth(dataset, profile)
        keyword = KeywordEvidenceRetriever()
        vector = PgVectorEvidenceRetriever(
            OllamaEmbeddingProvider(settings),
            factory,
            RequirementEmbeddingTextBuilder(),
            settings.ollama_embedding_model,
        )

        keyword_rankings = []
        vector_rankings = []
        for case in dataset.cases:
            keyword_rankings.append(
                keyword.retrieve(case.requirement, profile, top_k=CANDIDATE_DEPTH)
            )
            vector_rankings.append(
                vector.retrieve(case.requirement, profile, top_k=CANDIDATE_DEPTH)
            )

        vector_ids = [
            [candidate.evidence_id for candidate in ranking] for ranking in vector_rankings
        ]
        variants = [
            WeightedRrfVariantResult(
                name="Vector only",
                vector_weight=1,
                keyword_weight=None,
                evaluation=evaluate_rankings("Vector only", dataset, profile, vector_ids),
            )
        ]
        for vector_weight, keyword_weight in WEIGHTED_VARIANTS:
            name = f"Hybrid Vector:Keyword {vector_weight:g}:{keyword_weight:g}"
            fused_ids = [
                [
                    candidate.evidence_id
                    for candidate in weighted_rrf_fuse(
                        keyword_candidates,
                        vector_candidates,
                        keyword_weight=keyword_weight,
                        vector_weight=vector_weight,
                        top_k=CANDIDATE_DEPTH,
                    )
                ]
                for keyword_candidates, vector_candidates in zip(
                    keyword_rankings, vector_rankings, strict=True
                )
            ]
            variants.append(
                WeightedRrfVariantResult(
                    name=name,
                    vector_weight=vector_weight,
                    keyword_weight=keyword_weight,
                    evaluation=evaluate_rankings(name, dataset, profile, fused_ids),
                )
            )
    finally:
        engine.dispose()

    run = WeightedRrfExperimentRun(
        evaluation_version=dataset.evaluation_version,
        candidate_depth=CANDIDATE_DEPTH,
        final_top_k_values=[5, 10],
        rrf_k=RRF_K,
        variants=variants,
    )
    print("\nVariant | Recall@5 | Precision@5 | MRR | Hit@5 | Recall@10 | Precision@10 | Hit@10")
    for variant in variants:
        result = variant.evaluation
        print(
            f"{variant.name} | {result.mean_recall_at_5:.3f} | "
            f"{result.mean_precision_at_5:.3f} | {result.mrr:.3f} | "
            f"{result.hit_rate_at_5:.3f} | {result.mean_recall_at_10:.3f} | "
            f"{result.mean_precision_at_10:.3f} | {result.hit_rate_at_10:.3f}"
        )
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output_path = (
        arguments.output_dir / f"{dataset.evaluation_version}_weighted_rrf_{timestamp}.json"
    )
    save_weighted_rrf_experiment(run, output_path)
    print(f"result_file: {output_path}")
    print("success: true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
