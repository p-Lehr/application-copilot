"""Evaluation-only composition of unchanged production services and repository ports."""

from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.embedding import OllamaEmbeddingProvider
from application_agent.adapters.llm.ollama_provider import OllamaLLMProvider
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
from application_agent.domain.models import (
    CandidateProfile,
    JobAdvertisement,
    JobFitReport,
    StoredAnalysis,
)
from application_agent.evaluation.agent import (
    AgentEvaluationObservation,
    ObservedAgentExecutionPolicy,
    ObservedAgentPlanner,
    ObservedToolRegistry,
)
from application_agent.evaluation.full_system import CountingEmbeddingProvider, CountingLLMProvider
from application_agent.evidence_matcher import EvidenceMatcher
from application_agent.hard_blockers import HardBlockerEvaluator
from application_agent.recommendation_service import RecommendationService
from application_agent.requirement_embedding_text import RequirementEmbeddingTextBuilder
from application_agent.requirement_parser import RequirementParser
from application_agent.scoring import FitScorer
from application_agent.tools import build_tool_registry


class EvaluationProfileRepository:
    def __init__(self, profile: CandidateProfile) -> None:
        self._profiles: dict[str, CandidateProfile] = {}
        self.save(profile)

    def save(self, profile: CandidateProfile) -> None:
        self._profiles[profile.profile_id] = profile.model_copy(deep=True)

    def get_by_profile_id(self, profile_id: str) -> CandidateProfile | None:
        profile = self._profiles.get(profile_id)
        return profile.model_copy(deep=True) if profile is not None else None


class EvaluationJobRepository:
    def __init__(self) -> None:
        self._jobs: dict[str, JobAdvertisement] = {}

    def save(self, job: JobAdvertisement) -> None:
        self._jobs[job.job_id] = job.model_copy(deep=True)

    def get_by_job_id(self, job_id: str) -> JobAdvertisement | None:
        job = self._jobs.get(job_id)
        return job.model_copy(deep=True) if job is not None else None


class EvaluationAnalysisRepository:
    def __init__(self) -> None:
        self._analyses: dict[str, StoredAnalysis] = {}

    def save(self, *, analysis_id: str, profile_id: str, report: JobFitReport) -> None:
        self._analyses[analysis_id] = StoredAnalysis(
            analysis_id=analysis_id,
            job_id=report.job.job_id,
            profile_id=profile_id,
            recommendation=report.recommendation,
            fit_score=report.fit_score,
            matches=report.matches,
            metadata=report.metadata,
            created_at=datetime.now(UTC),
        ).model_copy(deep=True)

    def get_by_analysis_id(self, analysis_id: str) -> StoredAnalysis | None:
        analysis = self._analyses.get(analysis_id)
        return analysis.model_copy(deep=True) if analysis is not None else None


@dataclass
class EvaluationRuntime:
    """Fresh per workflow attempt; the counters include failed logical calls."""

    analyzer: AnalyzeJobUseCase
    orchestrator: AgentOrchestrator
    observation: AgentEvaluationObservation
    analysis_llm: CountingLLMProvider
    planner_llm: CountingLLMProvider
    embedding: CountingEmbeddingProvider


def build_evaluation_runtime(
    settings: Settings, factory: sessionmaker[Session], profile: CandidateProfile
) -> EvaluationRuntime:
    # Separate wrappers, same model configuration. No production DB write repository is built.
    provider = OllamaLLMProvider(settings)
    analysis_llm = CountingLLMProvider(provider)
    planner_llm = CountingLLMProvider(provider)
    embedding = CountingEmbeddingProvider(OllamaEmbeddingProvider(settings))
    parser = RequirementParser(analysis_llm, batch_size=settings.requirement_parser_batch_size)
    retriever = HybridEvidenceRetriever(
        KeywordEvidenceRetriever(),
        PgVectorEvidenceRetriever(
            embedding_provider=embedding,
            session_factory=factory,
            text_builder=RequirementEmbeddingTextBuilder(),
            model_name=settings.ollama_embedding_model,
        ),
    )
    matcher = EvidenceMatcher(analysis_llm)
    validator = ClaimValidator()
    scorer = FitScorer()
    blockers = HardBlockerEvaluator()
    recommender = RecommendationService()
    analyzer = AnalyzeJobUseCase(
        parser, retriever, matcher, validator, scorer, blockers, recommender
    )
    profiles = EvaluationProfileRepository(profile)
    saver = SaveAnalysisUseCase(profiles, EvaluationJobRepository(), EvaluationAnalysisRepository())
    observation = AgentEvaluationObservation()
    registry = ObservedToolRegistry(
        build_tool_registry(
            profile_repository=profiles,
            parser=parser,
            retriever=retriever,
            evidence_matcher=matcher,
            claim_validator=validator,
            fit_scorer=scorer,
            save_analysis=saver,
        ),
        observation,
    )
    orchestrator = AgentOrchestrator(
        planner=ObservedAgentPlanner(LLMAgentPlanner(planner_llm), observation),
        execution_policy=ObservedAgentExecutionPolicy(AgentExecutionPolicy(registry), observation),
        state_machine=AgentStateMachine(),
        registry=registry,
        analysis_finalizer=AnalysisFinalizer(blockers, recommender),
    )
    return EvaluationRuntime(
        analyzer, orchestrator, observation, analysis_llm, planner_llm, embedding
    )
