from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.llm.ollama_provider import OllamaLLMProvider
from application_agent.application import AgentOrchestrator, LLMAgentPlanner
from application_agent.composition import build_production_agent
from application_agent.config import Settings


def test_production_agent_composes_isolated_complete_allowlist() -> None:
    factory = sessionmaker[Session]()

    first = build_production_agent(Settings(), factory)
    second = build_production_agent(Settings(), factory)

    assert isinstance(first.orchestrator, AgentOrchestrator)
    assert isinstance(first.planner, LLMAgentPlanner)
    assert isinstance(first.planner._llm_provider, OllamaLLMProvider)
    assert first.planner._llm_provider is first.analysis.llm_provider
    assert first.registry.names() == (
        "load_candidate_profile",
        "parse_job_advertisement",
        "search_candidate_evidence",
        "match_requirement",
        "validate_claims",
        "calculate_fit_score",
        "save_analysis",
        "request_human_review",
    )
    assert first.registry is not second.registry
