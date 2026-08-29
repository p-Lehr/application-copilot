from typing import cast

from application_agent.ports import ProfileRepository, RetrievalProvider
from application_agent.tools import (
    CalculateFitScoreTool,
    LoadCandidateProfileTool,
    MatchRequirementTool,
    ParseJobAdvertisementTool,
    SaveAnalysisTool,
    SearchCandidateEvidenceTool,
    ValidateClaimsTool,
    build_tool_registry,
)
from application_agent.tools.calculate_fit_score import FitScoringService
from application_agent.tools.match_requirement import RequirementMatchingService
from application_agent.tools.parse_job_advertisement import JobAdvertisementParser
from application_agent.tools.save_analysis import AnalysisSavingService
from application_agent.tools.validate_claims import ClaimValidationService

EXPECTED_TOOL_NAMES = (
    "load_candidate_profile",
    "parse_job_advertisement",
    "search_candidate_evidence",
    "match_requirement",
    "validate_claims",
    "calculate_fit_score",
    "save_analysis",
    "request_human_review",
)


def test_builds_exact_complete_phase_19_allowlist_with_discovery_schemas() -> None:
    profile_repository = cast(ProfileRepository, object())
    parser = cast(JobAdvertisementParser, object())
    retriever = cast(RetrievalProvider, object())
    evidence_matcher = cast(RequirementMatchingService, object())
    claim_validator = cast(ClaimValidationService, object())
    fit_scorer = cast(FitScoringService, object())
    save_analysis = cast(AnalysisSavingService, object())
    registry = build_tool_registry(
        profile_repository=profile_repository,
        parser=parser,
        retriever=retriever,
        evidence_matcher=evidence_matcher,
        claim_validator=claim_validator,
        fit_scorer=fit_scorer,
        save_analysis=save_analysis,
    )

    assert registry.names() == EXPECTED_TOOL_NAMES
    assert len(registry.names()) == len(set(registry.names())) == 8
    definitions = registry.definitions()
    assert tuple(definition.name for definition in definitions) == EXPECTED_TOOL_NAMES
    assert all(definition.description for definition in definitions)
    assert all(definition.input_schema.get("type") == "object" for definition in definitions)
    assert all(definition.output_schema.get("type") == "object" for definition in definitions)
    assert (
        cast(LoadCandidateProfileTool, registry.get("load_candidate_profile"))._profile_repository
        is profile_repository
    )
    assert (
        cast(ParseJobAdvertisementTool, registry.get("parse_job_advertisement"))._parser is parser
    )
    assert (
        cast(SearchCandidateEvidenceTool, registry.get("search_candidate_evidence"))._retriever
        is retriever
    )
    assert (
        cast(MatchRequirementTool, registry.get("match_requirement"))._evidence_matcher
        is evidence_matcher
    )
    assert (
        cast(ValidateClaimsTool, registry.get("validate_claims"))._claim_validator
        is claim_validator
    )
    assert (
        cast(CalculateFitScoreTool, registry.get("calculate_fit_score"))._fit_scorer is fit_scorer
    )
    assert cast(SaveAnalysisTool, registry.get("save_analysis"))._save_analysis is save_analysis


def test_import_does_not_create_a_global_registry() -> None:
    import application_agent.tools.catalog as catalog

    assert all(
        value.__class__.__name__ != "ToolRegistry"
        for name, value in vars(catalog).items()
        if not name.startswith("__")
    )
