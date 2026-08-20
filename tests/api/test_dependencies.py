from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.embedding import OllamaEmbeddingProvider
from application_agent.adapters.retrieval import (
    HybridEvidenceRetriever,
    KeywordEvidenceRetriever,
    PgVectorEvidenceRetriever,
)
from application_agent.api.dependencies import get_analyze_job_use_case


def test_production_analysis_uses_hybrid_retrieval() -> None:
    session_factory = sessionmaker[Session]()
    use_case = get_analyze_job_use_case(session_factory)

    retriever = use_case._retrieval_provider
    assert isinstance(retriever, HybridEvidenceRetriever)
    assert isinstance(retriever._keyword_retriever, KeywordEvidenceRetriever)
    assert isinstance(retriever._vector_retriever, PgVectorEvidenceRetriever)
    assert isinstance(retriever._vector_retriever._embedding_provider, OllamaEmbeddingProvider)
