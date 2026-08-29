from copy import deepcopy
from typing import cast

import pytest
from pydantic import BaseModel

from application_agent.domain.enums import ClaimValidationResult, VerificationStatus
from application_agent.domain.models import (
    CandidateProfile,
    ClaimValidation,
    RequirementMatch,
    RolePreferences,
)
from application_agent.errors import EvidenceMatchingValidationError
from application_agent.tools import (
    Tool,
    ToolRegistry,
    ValidateClaimsInput,
    ValidateClaimsOutput,
    ValidateClaimsTool,
)


def requirement_match() -> RequirementMatch:
    return RequirementMatch(
        requirement_id="req-1",
        status=VerificationStatus.VERIFIED,
        evidence_ids=["ev-1"],
        confidence=0.9,
        explanation="Evidence-based assessment",
        human_review_required=True,
        warnings=["Verify recency"],
    )


def candidate_profile() -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Software engineer",
        role_preferences=RolePreferences(),
    )


class StubClaimValidator:
    def __init__(
        self,
        result: ClaimValidation | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[RequirementMatch, CandidateProfile]] = []

    def validate(
        self,
        match: RequirementMatch,
        profile: CandidateProfile,
    ) -> ClaimValidation:
        self.calls.append((match, profile))
        if self.error is not None:
            raise self.error
        if self.result is None:
            raise AssertionError("StubClaimValidator requires a result")
        return self.result


def validation(result: ClaimValidationResult) -> ClaimValidation:
    return ClaimValidation(
        requirement_id="req-1",
        result=result,
        reasons=[f"Unchanged reason for {result.value}"],
    )


def test_tool_contract_and_registry_schema_definition() -> None:
    tool = ValidateClaimsTool(StubClaimValidator(validation(ClaimValidationResult.APPROVED)))
    typed_tool = cast(Tool[ValidateClaimsInput, ValidateClaimsOutput], tool)
    registry = ToolRegistry()
    registry.register(tool)

    assert typed_tool.name == "validate_claims"
    assert issubclass(typed_tool.input_model, BaseModel)
    assert issubclass(typed_tool.output_model, BaseModel)
    definition = registry.definitions()[0]
    assert definition.input_schema == typed_tool.input_model.model_json_schema()
    assert definition.output_schema == typed_tool.output_model.model_json_schema()


@pytest.mark.parametrize(
    "result",
    [
        ClaimValidationResult.APPROVED,
        ClaimValidationResult.HUMAN_REVIEW_REQUIRED,
        ClaimValidationResult.REJECTED,
    ],
)
def test_tool_delegates_once_and_preserves_every_validation_result(
    result: ClaimValidationResult,
) -> None:
    expected = validation(result)
    validator = StubClaimValidator(expected)
    match = requirement_match()
    original_match = deepcopy(match)
    profile = candidate_profile()
    tool_input = ValidateClaimsInput(
        requirement_match=match,
        candidate_profile=profile,
    )

    output = ValidateClaimsTool(validator).execute(tool_input)

    assert validator.calls == [(tool_input.requirement_match, tool_input.candidate_profile)]
    assert output.claim_validation is expected
    assert output.claim_validation.result is result
    assert output.claim_validation.reasons == expected.reasons
    assert tool_input.requirement_match == original_match
    assert tool_input.requirement_match.human_review_required is True
    assert tool_input.requirement_match.warnings == ["Verify recency"]


def test_validator_errors_are_not_swallowed() -> None:
    error = EvidenceMatchingValidationError("controlled validation dependency failure")
    tool = ValidateClaimsTool(StubClaimValidator(error=error))

    with pytest.raises(EvidenceMatchingValidationError) as error_info:
        tool.execute(
            ValidateClaimsInput(
                requirement_match=requirement_match(),
                candidate_profile=candidate_profile(),
            )
        )

    assert error_info.value is error
