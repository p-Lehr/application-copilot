from typing import cast

import pytest
from pydantic import BaseModel, ValidationError

from application_agent.domain.enums import (
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import (
    CandidateProfile,
    EvidenceCandidate,
    JobRequirement,
    RequirementMatch,
    RolePreferences,
)
from application_agent.errors import EvidenceMatchingValidationError
from application_agent.evidence_matcher import MAX_EVIDENCE_CANDIDATES
from application_agent.tools import (
    MatchRequirementInput,
    MatchRequirementOutput,
    MatchRequirementTool,
    Tool,
    ToolRegistry,
)


def requirement() -> JobRequirement:
    return JobRequirement(
        requirement_id="req-1",
        description="Python experience",
        normalized_name="python",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="Python required",
    )


def profile() -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Software engineer",
        role_preferences=RolePreferences(),
    )


def candidates(count: int = 1) -> list[EvidenceCandidate]:
    return [
        EvidenceCandidate(evidence_id=f"ev-{index}", score=100 - index, reasons=["retrieved"])
        for index in range(count)
    ]


def requirement_match(
    status: VerificationStatus,
    *,
    transfer_reasoning: str | None = None,
    human_review_required: bool = False,
) -> RequirementMatch:
    return RequirementMatch(
        requirement_id="req-1",
        status=status,
        evidence_ids=[] if status is VerificationStatus.UNSUPPORTED else ["ev-0"],
        confidence=0.8,
        explanation="Matcher result",
        transfer_reasoning=transfer_reasoning,
        human_review_required=human_review_required,
        warnings=["Review warning"] if human_review_required else [],
    )


class StubMatcher:
    def __init__(
        self,
        result: RequirementMatch | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[JobRequirement, list[EvidenceCandidate], CandidateProfile]] = []

    def match(
        self,
        requirement: JobRequirement,
        candidates: list[EvidenceCandidate],
        profile: CandidateProfile,
    ) -> RequirementMatch:
        self.calls.append((requirement, candidates, profile))
        if self.error is not None:
            raise self.error
        if self.result is None:
            raise AssertionError("StubMatcher requires a result")
        return self.result


def test_tool_contract_and_registry_schema_definition() -> None:
    tool = MatchRequirementTool(StubMatcher(requirement_match(VerificationStatus.UNSUPPORTED)))
    typed_tool = cast(Tool[MatchRequirementInput, MatchRequirementOutput], tool)
    registry = ToolRegistry()
    registry.register(tool)

    assert typed_tool.name == "match_requirement"
    assert issubclass(typed_tool.input_model, BaseModel)
    assert issubclass(typed_tool.output_model, BaseModel)
    definition = registry.definitions()[0]
    assert definition.input_schema == typed_tool.input_model.model_json_schema()
    assert definition.output_schema == typed_tool.output_model.model_json_schema()


@pytest.mark.parametrize(
    ("status", "transfer_reasoning", "human_review_required"),
    [
        (VerificationStatus.VERIFIED, None, False),
        (VerificationStatus.PARTIALLY_VERIFIED, None, True),
        (VerificationStatus.INFERRED, "Transfer is explicit", False),
        (VerificationStatus.UNSUPPORTED, None, False),
    ],
)
def test_tool_delegates_once_and_preserves_match_without_new_decisions(
    status: VerificationStatus,
    transfer_reasoning: str | None,
    human_review_required: bool,
) -> None:
    expected = requirement_match(
        status,
        transfer_reasoning=transfer_reasoning,
        human_review_required=human_review_required,
    )
    matcher = StubMatcher(expected)
    tool_input = MatchRequirementInput(
        requirement=requirement(), candidates=candidates(), profile=profile()
    )

    output = MatchRequirementTool(matcher).execute(tool_input)

    assert matcher.calls == [(tool_input.requirement, tool_input.candidates, tool_input.profile)]
    assert output.requirement_match is expected
    assert output.requirement_match.status is status
    assert output.requirement_match.transfer_reasoning == transfer_reasoning
    assert output.requirement_match.human_review_required is human_review_required
    assert output.requirement_match.warnings == expected.warnings


def test_maximum_candidate_count_and_empty_list_are_accepted() -> None:
    maximum = MatchRequirementInput(
        requirement=requirement(),
        candidates=candidates(MAX_EVIDENCE_CANDIDATES),
        profile=profile(),
    )
    empty = MatchRequirementInput(requirement=requirement(), candidates=[], profile=profile())

    assert len(maximum.candidates) == MAX_EVIDENCE_CANDIDATES
    assert empty.candidates == []


def test_candidate_count_above_matcher_limit_is_rejected_by_pydantic() -> None:
    with pytest.raises(ValidationError):
        MatchRequirementInput(
            requirement=requirement(),
            candidates=candidates(MAX_EVIDENCE_CANDIDATES + 1),
            profile=profile(),
        )


def test_empty_candidates_delegate_matchers_existing_unsupported_behavior() -> None:
    expected = requirement_match(VerificationStatus.UNSUPPORTED)
    matcher = StubMatcher(expected)
    tool_input = MatchRequirementInput(requirement=requirement(), candidates=[], profile=profile())

    output = MatchRequirementTool(matcher).execute(tool_input)

    assert matcher.calls == [(tool_input.requirement, [], tool_input.profile)]
    assert output.requirement_match is expected
    assert output.requirement_match.status is VerificationStatus.UNSUPPORTED


def test_matcher_errors_are_not_swallowed() -> None:
    error = EvidenceMatchingValidationError("controlled matcher failure")
    tool = MatchRequirementTool(StubMatcher(error=error))

    with pytest.raises(EvidenceMatchingValidationError) as error_info:
        tool.execute(
            MatchRequirementInput(
                requirement=requirement(), candidates=candidates(), profile=profile()
            )
        )

    assert error_info.value is error
