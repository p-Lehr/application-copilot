"""Explicit composition of the complete Phase-19 tool allowlist."""

from application_agent.ports import ProfileRepository, RetrievalProvider
from application_agent.tools.calculate_fit_score import (
    CalculateFitScoreTool,
    FitScoringService,
)
from application_agent.tools.load_candidate_profile import LoadCandidateProfileTool
from application_agent.tools.match_requirement import (
    MatchRequirementTool,
    RequirementMatchingService,
)
from application_agent.tools.parse_job_advertisement import (
    JobAdvertisementParser,
    ParseJobAdvertisementTool,
)
from application_agent.tools.registry import ToolRegistry
from application_agent.tools.request_human_review import RequestHumanReviewTool
from application_agent.tools.save_analysis import AnalysisSavingService, SaveAnalysisTool
from application_agent.tools.search_candidate_evidence import SearchCandidateEvidenceTool
from application_agent.tools.validate_claims import ClaimValidationService, ValidateClaimsTool


def build_tool_registry(
    *,
    profile_repository: ProfileRepository,
    parser: JobAdvertisementParser,
    retriever: RetrievalProvider,
    evidence_matcher: RequirementMatchingService,
    claim_validator: ClaimValidationService,
    fit_scorer: FitScoringService,
    save_analysis: AnalysisSavingService,
) -> ToolRegistry:
    """Build the complete allowlist from already constructed application dependencies."""

    registry = ToolRegistry()
    registry.register(LoadCandidateProfileTool(profile_repository))
    registry.register(ParseJobAdvertisementTool(parser))
    registry.register(SearchCandidateEvidenceTool(retriever))
    registry.register(MatchRequirementTool(evidence_matcher))
    registry.register(ValidateClaimsTool(claim_validator))
    registry.register(CalculateFitScoreTool(fit_scorer))
    registry.register(SaveAnalysisTool(save_analysis))
    registry.register(RequestHumanReviewTool())
    return registry
