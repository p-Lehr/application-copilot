"""Evaluate Retrieval V1/V2 against keyword, exact-vector, and hybrid retrieval."""

import argparse
from datetime import UTC, datetime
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
    RetrievalEvaluationRun,
    RetrieverEvaluationResult,
    evaluate_retriever,
    save_evaluation_run,
    validate_ground_truth,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = PROJECT_ROOT / "data" / "profiles" / "patrick_profile.json"
EVALUATION_PATH = PROJECT_ROOT / "data" / "evaluations" / "retrieval_v1.json"
RESULTS_DIRECTORY = PROJECT_ROOT / "data" / "evaluations" / "retrieval_results"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=EVALUATION_PATH)
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIRECTORY)
    parser.add_argument(
        "--retriever",
        choices=("keyword", "vector", "hybrid", "all"),
        default="all",
    )
    return parser.parse_args()


def _print_case_results(
    dataset: RetrievalEvaluationDataset, results: list[RetrieverEvaluationResult]
) -> None:
    by_name = {result.retriever_name: result for result in results}
    for case_index, case in enumerate(dataset.cases):
        print(f"\n{case.case_id} - {case.requirement.normalized_name}")
        ground_truth = ", ".join(case.relevant_evidence_ids) or "<none>"
        print(f"Ground truth: {ground_truth}")
        for name in ("Keyword", "Vector", "Hybrid"):
            if name not in by_name:
                continue
            result = by_name[name].cases[case_index]
            metrics = result.metrics
            print(f"{name}: {', '.join(result.predicted_evidence_ids)}")
            print(
                f"  Recall@5={metrics.recall_at_5:.3f} "
                f"Precision@5={metrics.precision_at_5:.3f} "
                f"RR={metrics.reciprocal_rank:.3f} Hit@5={metrics.hit_at_5} "
                f"Recall@10={metrics.recall_at_10:.3f} "
                f"Precision@10={metrics.precision_at_10:.3f} "
                f"Hit@10={metrics.hit_at_10}"
            )


def _print_summary(results: list[RetrieverEvaluationResult]) -> None:
    print(
        "\nRetriever | Cases | Positive | Recall@5 | Precision@5 | MRR | Hit@5 "
        "| Recall@10 | Precision@10 | Hit@10 | Missed@10"
    )
    for result in results:
        print(
            f"{result.retriever_name:<9} | {result.number_of_cases:>5} "
            f"| {result.number_of_cases_with_relevant_evidence:>8} "
            f"| {result.mean_recall_at_5:.3f} "
            f"| {result.mean_precision_at_5:.3f} | {result.mrr:.3f} "
            f"| {result.hit_rate_at_5:.3f} | {result.mean_recall_at_10:.3f} "
            f"| {result.mean_precision_at_10:.3f} | {result.hit_rate_at_10:.3f} "
            f"| {result.missed_evidence_rate_at_10:.3f}"
        )


def _print_categories(results: list[RetrieverEvaluationResult]) -> None:
    print("\nCategory | Retriever | Cases | Positive | Recall@5 | Hit@5 | Recall@10 | Hit@10")
    for result in results:
        for category in result.categories:
            print(
                f"{category.category} | {result.retriever_name} | {category.number_of_cases} "
                f"| {category.number_of_positive_cases} | {category.mean_recall_at_5:.3f} "
                f"| {category.hit_rate_at_5:.3f} | {category.mean_recall_at_10:.3f} "
                f"| {category.hit_rate_at_10:.3f}"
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


def _selected_names(selection: str) -> tuple[str, ...]:
    if selection == "all":
        return ("Keyword", "Vector", "Hybrid")
    return (selection.title(),)


def main() -> int:
    arguments = parse_arguments()
    profile_from_file = CandidateProfile.model_validate_json(
        arguments.profile.read_text(encoding="utf-8")
    )
    dataset = RetrievalEvaluationDataset.model_validate_json(
        arguments.dataset.read_text(encoding="utf-8")
    )
    validate_ground_truth(dataset, profile_from_file)
    print(f"evaluation_version: {dataset.evaluation_version}")
    print(f"labeling_status: {dataset.labeling_status}")
    print(f"manually_labeled_cases: {len(dataset.cases)}")
    if not dataset.cases:
        print("metrics: unavailable until 15-20 cases are manually labeled")
        print("success: infrastructure_ready")
        return 0

    selected_names = _selected_names(arguments.retriever)
    keyword = KeywordEvidenceRetriever()
    results: list[RetrieverEvaluationResult] = []
    if selected_names == ("Keyword",):
        results.append(evaluate_retriever("Keyword", keyword, dataset, profile_from_file))
    else:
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
            vector = PgVectorEvidenceRetriever(
                OllamaEmbeddingProvider(settings),
                factory,
                RequirementEmbeddingTextBuilder(),
                settings.ollama_embedding_model,
            )
            hybrid = HybridEvidenceRetriever(keyword, vector)
            retrievers = {
                "Keyword": keyword,
                "Vector": vector,
                "Hybrid": hybrid,
            }
            results = [
                evaluate_retriever(name, retrievers[name], dataset, profile)
                for name in selected_names
            ]
        finally:
            engine.dispose()

    _print_case_results(dataset, results)
    _print_summary(results)
    _print_categories(results)
    if len(results) > 1:
        _print_differences(dataset, results)
    run = RetrievalEvaluationRun(
        evaluation_version=dataset.evaluation_version,
        top_k=10,
        results=results,
    )
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output_path = arguments.output_dir / f"{dataset.evaluation_version}_{timestamp}.json"
    save_evaluation_run(run, output_path)
    print(f"result_file: {output_path}")
    print("success: true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
