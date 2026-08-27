"""Export unchanged Vector or production Hybrid candidates for Matching V1 evaluation."""

import argparse
import json
from pathlib import Path

from application_agent.adapters.embedding import OllamaEmbeddingProvider
from application_agent.adapters.persistence import PostgreSQLProfileRepository
from application_agent.adapters.persistence.database import create_db_engine, create_session_factory
from application_agent.adapters.retrieval import (
    HybridEvidenceRetriever,
    KeywordEvidenceRetriever,
    PgVectorEvidenceRetriever,
)
from application_agent.adapters.retrieval.limits import MAX_RETRIEVAL_TOP_K
from application_agent.config import Settings
from application_agent.domain.models import CandidateProfile
from application_agent.matching import (
    MatchingEvaluationDataset,
    build_retrieval_candidate_dataset,
)
from application_agent.ports import RetrievalProvider
from application_agent.requirement_embedding_text import RequirementEmbeddingTextBuilder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "evaluations" / "matching_v1_labeled.json"
DEFAULT_PROFILE_PATH = PROJECT_ROOT / "data" / "profiles" / "patrick_profile.json"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--retriever", choices=("vector", "hybrid"), required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE_PATH)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output file.")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    if arguments.output.exists() and not arguments.force:
        raise FileExistsError(
            f"Output already exists: {arguments.output}. Use --force to overwrite it."
        )
    if not 1 <= arguments.top_k <= MAX_RETRIEVAL_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_RETRIEVAL_TOP_K}")
    dataset = MatchingEvaluationDataset.model_validate_json(
        arguments.dataset.read_text(encoding="utf-8")
    )
    profile_from_file = CandidateProfile.model_validate_json(
        arguments.profile.read_text(encoding="utf-8")
    )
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
        vector = PgVectorEvidenceRetriever(
            OllamaEmbeddingProvider(settings),
            factory,
            RequirementEmbeddingTextBuilder(),
            settings.ollama_embedding_model,
        )
        retriever: RetrievalProvider
        retriever_name: str
        if arguments.retriever == "vector":
            retriever = vector
            retriever_name = "Vector"
        else:
            retriever = HybridEvidenceRetriever(KeywordEvidenceRetriever(), vector)
            retriever_name = "Hybrid"
        candidates = build_retrieval_candidate_dataset(
            retriever_name=retriever_name,
            retriever=retriever,
            dataset=dataset,
            profile=profile,
            top_k=arguments.top_k,
        )
    finally:
        engine.dispose()

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(candidates.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"configuration_name: {candidates.configuration_name}")
    print(f"retriever_name: {candidates.retriever_name}")
    print(f"candidate_depth: {candidates.candidate_depth}")
    print(f"number_of_cases: {candidates.number_of_cases}")
    print(f"saved: {arguments.output}")
    print("success: true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
