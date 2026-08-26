"""Index all persisted evidence for the configured local candidate profile."""

import traceback
from pathlib import Path

from application_agent.adapters.embedding import OllamaEmbeddingProvider
from application_agent.adapters.persistence import (
    PostgreSQLEvidenceEmbeddingRepository,
    PostgreSQLProfileRepository,
)
from application_agent.adapters.persistence.database import create_db_engine, create_session_factory
from application_agent.application import IndexEvidenceEmbeddingsUseCase
from application_agent.config import Settings
from application_agent.domain.models import CandidateProfile
from application_agent.errors import PersistenceError
from application_agent.evidence_embedding_text import EvidenceEmbeddingTextBuilder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = PROJECT_ROOT / "data" / "profiles" / "patrick_profile.json"


def main() -> int:
    settings = Settings()
    if settings.database_url is None:
        print("success: false (DATABASE_URL is not configured)")
        return 1

    configured_profile = CandidateProfile.model_validate_json(
        PROFILE_PATH.read_text(encoding="utf-8")
    )
    engine = create_db_engine(settings.database_url)
    factory = create_session_factory(engine)
    try:
        PostgreSQLProfileRepository(factory).save(configured_profile)
        profile = configured_profile
        use_case = IndexEvidenceEmbeddingsUseCase(
            OllamaEmbeddingProvider(settings),
            PostgreSQLEvidenceEmbeddingRepository(factory),
            EvidenceEmbeddingTextBuilder(),
            settings.ollama_embedding_model,
        )
        result = use_case.index_profile(profile)
    except PersistenceError as error:
        print(f"success: false ({type(error).__name__})")
        print(f"message: {error}")
        print(f"cause: {error.__cause__!r}")
        traceback.print_exc()
        return 1
    finally:
        engine.dispose()

    print(f"profile_id: {profile.profile_id}")
    print(f"embedding_model: {settings.ollama_embedding_model}")
    print(f"evidence_items: {len(profile.evidence_items)}")
    print(f"indexed: {result.indexed}")
    print("success: true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
