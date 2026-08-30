"""Reusable production composition for deterministic and controlled-agent workflows."""

from dataclasses import dataclass

from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.embedding import OllamaEmbeddingProvider
from application_agent.adapters.llm.ollama_provider import OllamaLLMProvider
from application_agent.adapters.persistence import (
    PostgreSQLAnalysisRepository,
    PostgreSQLJobRepository,
    PostgreSQLProfileRepository,
)
from application_agent.adapters.retrieval import (
    HybridEvidenceRetriever,
    KeywordEvidenceRetriever,
    PgVectorEvidenceRetriever,
)
from application_agent.application import (
    AgentExecutionPolicy,
    AgentOrchestrator,
    AgentStateMachine,
    AnalysisFinalizer,
    AnalyzeJobUseCase,
    LLMAgentPlanner,
    SaveAnalysisUseCase,
)
from application_agent.claim_validator import ClaimValidator
from application_agent.config import Settings
from application_agent.evidence_matcher import EvidenceMatcher
from application_agent.hard_blockers import HardBlockerEvaluator
from application_agent.recommendation_service import RecommendationService
from application_agent.requirement_embedding_text import RequirementEmbeddingTextBuilder
from application_agent.requirement_parser import RequirementParser
from application_agent.scoring import FitScorer
from application_agent.tools import ToolRegistry, build_tool_registry


@dataclass(frozen=True)
class ProductionAnalysisComponents:
    llm_provider: OllamaLLMProvider
    requirement_parser: RequirementParser
    retriever: HybridEvidenceRetriever
    evidence_matcher: EvidenceMatcher
    claim_validator: ClaimValidator
    fit_scorer: FitScorer
    hard_blocker_evaluator: HardBlockerEvaluator
    recommendation_service: RecommendationService


@dataclass(frozen=True)
class ProductionAgentComponents:
    orchestrator: AgentOrchestrator
    registry: ToolRegistry
    planner: LLMAgentPlanner
    analysis: ProductionAnalysisComponents


def build_production_analysis_components(
    settings: Settings,
    factory: sessionmaker[Session],
) -> ProductionAnalysisComponents:
    """Build the shared model, retrieval, matching, and decision services once."""

    llm_provider = OllamaLLMProvider(settings)
    retriever = HybridEvidenceRetriever(
        KeywordEvidenceRetriever(),
        PgVectorEvidenceRetriever(
            embedding_provider=OllamaEmbeddingProvider(settings),
            session_factory=factory,
            text_builder=RequirementEmbeddingTextBuilder(),
            model_name=settings.ollama_embedding_model,
        ),
    )
    return ProductionAnalysisComponents(
        llm_provider=llm_provider,
        requirement_parser=RequirementParser(
            llm_provider, batch_size=settings.requirement_parser_batch_size
        ),
        retriever=retriever,
        evidence_matcher=EvidenceMatcher(llm_provider),
        claim_validator=ClaimValidator(),
        fit_scorer=FitScorer(),
        hard_blocker_evaluator=HardBlockerEvaluator(),
        recommendation_service=RecommendationService(),
    )


def build_production_analyze_job_use_case(
    settings: Settings,
    factory: sessionmaker[Session],
) -> AnalyzeJobUseCase:
    components = build_production_analysis_components(settings, factory)
    return AnalyzeJobUseCase(
        requirement_parser=components.requirement_parser,
        retrieval_provider=components.retriever,
        evidence_matcher=components.evidence_matcher,
        claim_validator=components.claim_validator,
        fit_scorer=components.fit_scorer,
        hard_blocker_evaluator=components.hard_blocker_evaluator,
        recommendation_service=components.recommendation_service,
    )


def build_production_agent(
    settings: Settings,
    factory: sessionmaker[Session],
) -> ProductionAgentComponents:
    """Compose one isolated controlled agent with the complete eight-tool allowlist."""

    analysis = build_production_analysis_components(settings, factory)
    profile_repository = PostgreSQLProfileRepository(factory)
    save_analysis = SaveAnalysisUseCase(
        profile_repository,
        PostgreSQLJobRepository(factory),
        PostgreSQLAnalysisRepository(factory),
    )
    registry = build_tool_registry(
        profile_repository=profile_repository,
        parser=analysis.requirement_parser,
        retriever=analysis.retriever,
        evidence_matcher=analysis.evidence_matcher,
        claim_validator=analysis.claim_validator,
        fit_scorer=analysis.fit_scorer,
        save_analysis=save_analysis,
    )
    planner = LLMAgentPlanner(analysis.llm_provider)
    orchestrator = AgentOrchestrator(
        planner=planner,
        execution_policy=AgentExecutionPolicy(registry),
        state_machine=AgentStateMachine(),
        registry=registry,
        analysis_finalizer=AnalysisFinalizer(
            analysis.hard_blocker_evaluator,
            analysis.recommendation_service,
        ),
    )
    return ProductionAgentComponents(
        orchestrator=orchestrator,
        registry=registry,
        planner=planner,
        analysis=analysis,
    )
