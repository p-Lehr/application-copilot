"""Run Retrieval Evaluation V1 against keyword, exact-vector, and hybrid retrieval."""

from pathlib import Path

from application_agent.adapters.embedding import OllamaEmbeddingProvider
from application_agent.adapters.persistence import PostgreSQLProfileRepository
from application_agent.adapters.persistence.database import create_db_engine, create_session_factory
from application_agent.adapters.retrieval import (
    HybridEvidenceRetriever,
    KeywordEvidenceRetriever,
    PgVectorEvidenceRetriever,
)
from application_agent.config import Settings
from application_agent.domain.models import CandidateProfile
from application_agent.requirement_embedding_text import RequirementEmbeddingTextBuilder
from application_agent.retrieval.evaluation import (
    RetrievalEvaluationDataset,
    RetrieverEvaluationResult,
    evaluate_retriever,
    validate_ground_truth,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = PROJECT_ROOT / "data" / "profiles" / "patrick_profile.json"
EVALUATION_PATH = PROJECT_ROOT / "data" / "evaluations" / "retrieval_v1.json"


def _print_case_results(
    dataset: RetrievalEvaluationDataset, results: list[RetrieverEvaluationResult]
) -> None:
    by_name = {result.retriever_name: result for result in results}
    for case_index, case in enumerate(dataset.cases):
        print(f"\n{case.case_id} - {case.requirement.normalized_name}")
        print(f"Ground truth: {', '.join(case.relevant_evidence_ids)}")
        for name in ("Keyword", "Vector", "Hybrid"):
            result = by_name[name].cases[case_index]
            metrics = result.metrics
            print(f"{name}: {', '.join(result.predicted_evidence_ids)}")
            print(
                f"  Recall@5={metrics.recall_at_5:.3f} "
                f"Precision@5={metrics.precision_at_5:.3f} "
                f"RR={metrics.reciprocal_rank:.3f} Hit@5={metrics.hit_at_5}"
            )


def _print_summary(results: list[RetrieverEvaluationResult]) -> None:
    print("\nRetriever | Recall@5 | Precision@5 | MRR | Hit@5")
    print("----------|----------|-------------|-----|------")
    for result in results:
        print(
            f"{result.retriever_name:<9} | {result.mean_recall_at_5:.3f} "
            f"| {result.mean_precision_at_5:.3f} | {result.mrr:.3f} "
            f"| {result.hit_rate_at_5:.3f}"
        )


def _print_differences(
    dataset: RetrievalEvaluationDataset, results: list[RetrieverEvaluationResult]
) -> None:
    print("\nCases with differing Recall@5:")
    for case, case_results in zip(
        dataset.cases,
        zip(*(result.cases for result in results), strict=True),
        strict=True,
    ):
        recalls = [item.metrics.recall_at_5 for item in case_results]
        if len(set(recalls)) > 1:
            values = ", ".join(
                f"{result.retriever_name}={case_result.metrics.recall_at_5:.3f}"
                for result, case_result in zip(results, case_results, strict=True)
            )
            print(f"- {case_results[0].case_id}: {values}")
            relevant = set(case.relevant_evidence_ids)
            keyword_hits = relevant & set(case_results[0].predicted_evidence_ids)
            vector_hits = relevant & set(case_results[1].predicted_evidence_ids)
            hybrid_hits = relevant & set(case_results[2].predicted_evidence_ids)
            if vector_hits - keyword_hits:
                print(f"  vector-only relevant: {', '.join(sorted(vector_hits - keyword_hits))}")
            if keyword_hits - vector_hits:
                print(f"  keyword-only relevant: {', '.join(sorted(keyword_hits - vector_hits))}")
            recovered = hybrid_hits - (keyword_hits & vector_hits)
            if recovered:
                print(f"  hybrid recovered: {', '.join(sorted(recovered))}")
            lost = (keyword_hits | vector_hits) - hybrid_hits
            if lost:
                print(f"  hybrid lost: {', '.join(sorted(lost))}")


def main() -> int:
    profile_from_file = CandidateProfile.model_validate_json(
        PROFILE_PATH.read_text(encoding="utf-8")
    )
    dataset = RetrievalEvaluationDataset.model_validate_json(
        EVALUATION_PATH.read_text(encoding="utf-8")
    )
    validate_ground_truth(dataset, profile_from_file)
    print(f"evaluation_version: {dataset.evaluation_version}")
    print(f"labeling_status: {dataset.labeling_status}")
    print(f"manually_labeled_cases: {len(dataset.cases)}")
    if not dataset.cases:
        print("metrics: unavailable until 15-20 cases are manually labeled")
        print("success: infrastructure_ready")
        return 0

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
        hybrid = HybridEvidenceRetriever(keyword, vector)
        results = [
            evaluate_retriever("Keyword", keyword, dataset, profile),
            evaluate_retriever("Vector", vector, dataset, profile),
            evaluate_retriever("Hybrid", hybrid, dataset, profile),
        ]
    finally:
        engine.dispose()

    _print_case_results(dataset, results)
    _print_summary(results)
    _print_differences(dataset, results)
    print("success: true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
