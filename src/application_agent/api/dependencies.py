from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.embedding import OllamaEmbeddingProvider
from application_agent.adapters.llm.ollama_provider import OllamaLLMProvider
from application_agent.adapters.persistence import (
    PostgreSQLAnalysisRepository,
    PostgreSQLJobRepository,
    PostgreSQLProfileRepository,
)
from application_agent.adapters.persistence.database import create_db_engine, create_session_factory
from application_agent.adapters.retrieval import (
    HybridEvidenceRetriever,
    KeywordEvidenceRetriever,
    PgVectorEvidenceRetriever,
)
from application_agent.application import (
    AnalyzeAndPersistJobUseCase,
    AnalyzeJobUseCase,
    SaveAnalysisUseCase,
)
from application_agent.claim_validator import ClaimValidator
from application_agent.config import Settings
from application_agent.domain.models import CandidateProfile
from application_agent.errors import DatabaseUnavailableError
from application_agent.evidence_matcher import EvidenceMatcher
from application_agent.hard_blockers import HardBlockerEvaluator
from application_agent.ports import AnalysisRepository, JobRepository, ProfileRepository
from application_agent.recommendation_service import RecommendationService
from application_agent.requirement_embedding_text import RequirementEmbeddingTextBuilder
from application_agent.requirement_parser import RequirementParser
from application_agent.scoring import FitScorer


@lru_cache
def get_database_engine() -> Engine:
    database_url = Settings().database_url
    if not database_url:
        raise DatabaseUnavailableError("DATABASE_URL is not configured")
    return create_db_engine(database_url)


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    return create_session_factory(get_database_engine())


def check_readiness(engine: Annotated[Engine, Depends(get_database_engine)]) -> bool:
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError:
        return False


def get_candidate_profile() -> CandidateProfile:
    profile_path = Settings().candidate_profile_path
    return CandidateProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))


def get_analyze_job_use_case(
    factory: Annotated[sessionmaker[Session], Depends(get_session_factory)],
) -> AnalyzeJobUseCase:
    settings = Settings()
    llm_provider = OllamaLLMProvider(settings)
    keyword_retriever = KeywordEvidenceRetriever()
    vector_retriever = PgVectorEvidenceRetriever(
        embedding_provider=OllamaEmbeddingProvider(settings),
        session_factory=factory,
        text_builder=RequirementEmbeddingTextBuilder(),
        model_name=settings.ollama_embedding_model,
    )
    return AnalyzeJobUseCase(
        requirement_parser=RequirementParser(
            llm_provider, batch_size=settings.requirement_parser_batch_size
        ),
        retrieval_provider=HybridEvidenceRetriever(keyword_retriever, vector_retriever),
        evidence_matcher=EvidenceMatcher(llm_provider),
        claim_validator=ClaimValidator(),
        fit_scorer=FitScorer(),
        hard_blocker_evaluator=HardBlockerEvaluator(),
        recommendation_service=RecommendationService(),
    )


def get_profile_repository(
    factory: Annotated[sessionmaker[Session], Depends(get_session_factory)],
) -> ProfileRepository:
    return PostgreSQLProfileRepository(factory)


def get_job_repository(
    factory: Annotated[sessionmaker[Session], Depends(get_session_factory)],
) -> JobRepository:
    return PostgreSQLJobRepository(factory)


def get_analysis_repository(
    factory: Annotated[sessionmaker[Session], Depends(get_session_factory)],
) -> AnalysisRepository:
    return PostgreSQLAnalysisRepository(factory)


def get_save_analysis_use_case(
    profiles: Annotated[ProfileRepository, Depends(get_profile_repository)],
    jobs: Annotated[JobRepository, Depends(get_job_repository)],
    analyses: Annotated[AnalysisRepository, Depends(get_analysis_repository)],
) -> SaveAnalysisUseCase:
    return SaveAnalysisUseCase(profiles, jobs, analyses)


def get_analyze_and_persist_use_case(
    analyze_job: Annotated[AnalyzeJobUseCase, Depends(get_analyze_job_use_case)],
    save_analysis: Annotated[SaveAnalysisUseCase, Depends(get_save_analysis_use_case)],
) -> AnalyzeAndPersistJobUseCase:
    return AnalyzeAndPersistJobUseCase(analyze_job, save_analysis)
