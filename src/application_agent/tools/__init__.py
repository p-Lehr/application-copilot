"""Safe, framework-neutral tool contracts and allowlist registry."""

from application_agent.tools.base import Tool, ToolDefinition
from application_agent.tools.calculate_fit_score import (
    CalculateFitScoreInput,
    CalculateFitScoreOutput,
    CalculateFitScoreTool,
)
from application_agent.tools.catalog import build_tool_registry
from application_agent.tools.load_candidate_profile import (
    LoadCandidateProfileInput,
    LoadCandidateProfileOutput,
    LoadCandidateProfileTool,
)
from application_agent.tools.match_requirement import (
    MatchRequirementInput,
    MatchRequirementOutput,
    MatchRequirementTool,
)
from application_agent.tools.parse_job_advertisement import (
    ParseJobAdvertisementInput,
    ParseJobAdvertisementOutput,
    ParseJobAdvertisementTool,
)
from application_agent.tools.registry import ToolRegistry
from application_agent.tools.request_human_review import (
    RequestHumanReviewInput,
    RequestHumanReviewOutput,
    RequestHumanReviewTool,
)
from application_agent.tools.save_analysis import (
    SaveAnalysisInput,
    SaveAnalysisOutput,
    SaveAnalysisTool,
)
from application_agent.tools.search_candidate_evidence import (
    SearchCandidateEvidenceInput,
    SearchCandidateEvidenceOutput,
    SearchCandidateEvidenceTool,
)
from application_agent.tools.validate_claims import (
    ValidateClaimsInput,
    ValidateClaimsOutput,
    ValidateClaimsTool,
)

__all__ = [
    "CalculateFitScoreInput",
    "CalculateFitScoreOutput",
    "CalculateFitScoreTool",
    "LoadCandidateProfileInput",
    "LoadCandidateProfileOutput",
    "LoadCandidateProfileTool",
    "MatchRequirementInput",
    "MatchRequirementOutput",
    "MatchRequirementTool",
    "ParseJobAdvertisementInput",
    "ParseJobAdvertisementOutput",
    "ParseJobAdvertisementTool",
    "RequestHumanReviewInput",
    "RequestHumanReviewOutput",
    "RequestHumanReviewTool",
    "SaveAnalysisInput",
    "SaveAnalysisOutput",
    "SaveAnalysisTool",
    "SearchCandidateEvidenceInput",
    "SearchCandidateEvidenceOutput",
    "SearchCandidateEvidenceTool",
    "Tool",
    "ToolDefinition",
    "ToolRegistry",
    "ValidateClaimsInput",
    "ValidateClaimsOutput",
    "ValidateClaimsTool",
    "build_tool_registry",
]
