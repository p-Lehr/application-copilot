"""Manual semantic evidence retrieval smoke test using Ollama and pgvector."""

from pathlib import Path

from application_agent.adapters.embedding import OllamaEmbeddingProvider
from application_agent.adapters.persistence import PostgreSQLProfileRepository
from application_agent.adapters.persistence.database import create_db_engine, create_session_factory
from application_agent.adapters.retrieval import PgVectorEvidenceRetriever
from application_agent.config import Settings
from application_agent.domain.enums import RequirementCategory, RequirementObligation
from application_agent.domain.models import CandidateProfile, JobRequirement
from application_agent.requirement_embedding_text import RequirementEmbeddingTextBuilder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = PROJECT_ROOT / "data" / "profiles" / "patrick_profile.json"
REQUIREMENT_TEXT = (
    "Erfahrung mit der Entwicklung und Optimierung von ETL- und Datenpipelines in AWS"
)


def main() -> int:
    settings = Settings()
    if settings.database_url is None:
        print("success: false (DATABASE_URL is not configured)")
        return 1
    configured_profile = CandidateProfile.model_validate_json(
        PROFILE_PATH.read_text(encoding="utf-8")
    )
    requirement = JobRequirement(
        requirement_id="vector-smoke-requirement",
        description=REQUIREMENT_TEXT,
        normalized_name="AWS ETL Data Pipelines",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text=REQUIREMENT_TEXT,
        mentioned_technologies=["AWS", "ETL"],
    )
    engine = create_db_engine(settings.database_url)
    factory = create_session_factory(engine)
    try:
        profile = PostgreSQLProfileRepository(factory).get_by_profile_id(
            configured_profile.profile_id
        )
        if profile is None:
            print("success: false (configured profile is not persisted)")
            return 1
        retriever = PgVectorEvidenceRetriever(
            OllamaEmbeddingProvider(settings),
            factory,
            RequirementEmbeddingTextBuilder(),
            settings.ollama_embedding_model,
        )
        candidates = retriever.retrieve(requirement, profile, top_k=5)
    finally:
        engine.dispose()

    print(f"requirement: {REQUIREMENT_TEXT}")
    print(f"embedding_model: {settings.ollama_embedding_model}")
    print("top_k: 5")
    for index, candidate in enumerate(candidates, start=1):
        similarity = candidate.score / 10_000
        print(f"{index}. {candidate.evidence_id}")
        print(f"   similarity: {similarity:.4f}")
    print("success: true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
