import json
from pathlib import Path

import pytest
from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.embedding import OllamaEmbeddingProvider
from application_agent.adapters.retrieval import (
    HybridEvidenceRetriever,
    KeywordEvidenceRetriever,
    PgVectorEvidenceRetriever,
)
from application_agent.api.dependencies import get_analyze_job_use_case, get_candidate_profile


def test_candidate_profile_is_loaded_from_configured_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile_path = tmp_path / "configured_profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "profile_id": "configured_profile",
                "summary": "Configured Candidate",
                "role_preferences": {},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CANDIDATE_PROFILE_PATH", str(profile_path))

    profile = get_candidate_profile()

    assert profile.profile_id == "configured_profile"


def test_production_analysis_uses_hybrid_retrieval() -> None:
    session_factory = sessionmaker[Session]()
    use_case = get_analyze_job_use_case(session_factory)

    retriever = use_case._retrieval_provider
    assert isinstance(retriever, HybridEvidenceRetriever)
    assert isinstance(retriever._keyword_retriever, KeywordEvidenceRetriever)
    assert isinstance(retriever._vector_retriever, PgVectorEvidenceRetriever)
    assert isinstance(retriever._vector_retriever._embedding_provider, OllamaEmbeddingProvider)
