"""Tool adapter for loading a candidate profile through its repository port."""

from pydantic import BaseModel

from application_agent.domain.models import CandidateProfile
from application_agent.domain.models.types import NonEmptyStr
from application_agent.errors import ResourceNotFoundError
from application_agent.ports import ProfileRepository


class LoadCandidateProfileInput(BaseModel):
    profile_id: NonEmptyStr


class LoadCandidateProfileOutput(BaseModel):
    candidate_profile: CandidateProfile


class LoadCandidateProfileTool:
    """Load one profile by business ID through the injected repository port."""

    name = "load_candidate_profile"
    description = "Load a structured candidate profile by its business profile ID."
    input_model = LoadCandidateProfileInput
    output_model = LoadCandidateProfileOutput

    def __init__(self, profile_repository: ProfileRepository) -> None:
        self._profile_repository = profile_repository

    def execute(self, tool_input: LoadCandidateProfileInput) -> LoadCandidateProfileOutput:
        profile = self._profile_repository.get_by_profile_id(tool_input.profile_id)
        if profile is None:
            raise ResourceNotFoundError(f"Unknown profile {tool_input.profile_id}")
        return self.output_model(candidate_profile=profile)
