from pathlib import Path

from application_agent.adapters.llm.ollama_provider import OllamaLLMProvider
from application_agent.adapters.retrieval import KeywordEvidenceRetriever
from application_agent.application import AnalyzeJobUseCase
from application_agent.claim_validator import ClaimValidator
from application_agent.config import Settings
from application_agent.domain.models import CandidateProfile
from application_agent.evidence_matcher import EvidenceMatcher
from application_agent.hard_blockers import HardBlockerEvaluator
from application_agent.recommendation_service import RecommendationService
from application_agent.requirement_parser import RequirementParser
from application_agent.scoring import FitScorer

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROFILE_PATH = PROJECT_ROOT / "data" / "profiles" / "patrick_profile.json"


def check_readiness() -> bool:
    return True


def get_candidate_profile() -> CandidateProfile:
    return CandidateProfile.model_validate_json(PROFILE_PATH.read_text(encoding="utf-8"))


def get_analyze_job_use_case() -> AnalyzeJobUseCase:
    settings = Settings()
    llm_provider = OllamaLLMProvider(settings)

    return AnalyzeJobUseCase(
        requirement_parser=RequirementParser(llm_provider),
        retrieval_provider=KeywordEvidenceRetriever(),
        evidence_matcher=EvidenceMatcher(llm_provider),
        claim_validator=ClaimValidator(),
        fit_scorer=FitScorer(),
        hard_blocker_evaluator=HardBlockerEvaluator(),
        recommendation_service=RecommendationService(),
    )
