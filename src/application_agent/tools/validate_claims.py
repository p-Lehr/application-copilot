"""Tool adapter for the existing deterministic claim validator."""

from typing import Protocol

from pydantic import BaseModel

from application_agent.domain.models import CandidateProfile, ClaimValidation, RequirementMatch


class ClaimValidationService(Protocol):
    """Narrow dependency required by the tool adapter."""

    def validate(
        self,
        match: RequirementMatch,
        profile: CandidateProfile,
    ) -> ClaimValidation: ...


class ValidateClaimsInput(BaseModel):
    requirement_match: RequirementMatch
    candidate_profile: CandidateProfile


class ValidateClaimsOutput(BaseModel):
    claim_validation: ClaimValidation


class ValidateClaimsTool:
    """Validate the boundary and delegate all claim rules to ClaimValidator."""

    name = "validate_claims"
    description = "Validate that a requirement match is supported by candidate evidence."
    input_model = ValidateClaimsInput
    output_model = ValidateClaimsOutput

    def __init__(self, claim_validator: ClaimValidationService) -> None:
        self._claim_validator = claim_validator

    def execute(self, tool_input: ValidateClaimsInput) -> ValidateClaimsOutput:
        validation = self._claim_validator.validate(
            tool_input.requirement_match,
            tool_input.candidate_profile,
        )
        return self.output_model(claim_validation=validation)
