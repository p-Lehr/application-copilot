from typing import cast

import pytest
from pydantic import BaseModel, ValidationError

from application_agent.adapters.retrieval.limits import MAX_RETRIEVAL_TOP_K
from application_agent.domain.enums import (
    RequirementCategory,
    RequirementObligation,
)
from application_agent.domain.models import (
    CandidateProfile,
    EvidenceCandidate,
    JobRequirement,
    RolePreferences,
)
from application_agent.errors import EmbeddingProviderError
from application_agent.tools import (
    SearchCandidateEvidenceInput,
    SearchCandidateEvidenceOutput,
    SearchCandidateEvidenceTool,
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


class StubRetriever:
    def __init__(
        self,
        result: list[EvidenceCandidate] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result if result is not None else []
        self.error = error
        self.calls: list[tuple[JobRequirement, CandidateProfile, int]] = []

    def retrieve(
        self,
        requirement: JobRequirement,
        profile: CandidateProfile,
        top_k: int = 5,
    ) -> list[EvidenceCandidate]:
        self.calls.append((requirement, profile, top_k))
        if self.error is not None:
            raise self.error
        return self.result


def test_tool_contract_and_registry_schema_definition() -> None:
    tool = SearchCandidateEvidenceTool(StubRetriever())
    typed_tool = cast(Tool[SearchCandidateEvidenceInput, SearchCandidateEvidenceOutput], tool)
    registry = ToolRegistry()
    registry.register(tool)

    assert typed_tool.name == "search_candidate_evidence"
    assert issubclass(typed_tool.input_model, BaseModel)
    assert issubclass(typed_tool.output_model, BaseModel)
    definition = registry.definitions()[0]
    assert definition.input_schema == typed_tool.input_model.model_json_schema()
    assert definition.output_schema == typed_tool.output_model.model_json_schema()


def test_tool_delegates_once_and_preserves_candidate_order_and_identity() -> None:
    expected = [
        EvidenceCandidate(evidence_id="ev-2", score=900, reasons=["first"]),
        EvidenceCandidate(evidence_id="ev-1", score=100, reasons=["second"]),
    ]
    retriever = StubRetriever(expected)
    tool = SearchCandidateEvidenceTool(retriever)
    tool_input = SearchCandidateEvidenceInput(requirement=requirement(), profile=profile(), top_k=2)

    output = tool.execute(tool_input)

    assert retriever.calls == [(tool_input.requirement, tool_input.profile, 2)]
    assert output.candidates == expected
    assert all(
        actual is original for actual, original in zip(output.candidates, expected, strict=True)
    )
    assert [candidate.evidence_id for candidate in output.candidates] == ["ev-2", "ev-1"]
    assert not hasattr(output, "matches")


def test_empty_candidate_list_is_a_successful_output() -> None:
    output = SearchCandidateEvidenceTool(StubRetriever()).execute(
        SearchCandidateEvidenceInput(requirement=requirement(), profile=profile())
    )

    assert output.candidates == []


@pytest.mark.parametrize("top_k", [1, MAX_RETRIEVAL_TOP_K])
def test_existing_top_k_bounds_are_accepted(top_k: int) -> None:
    validated = SearchCandidateEvidenceInput(
        requirement=requirement(), profile=profile(), top_k=top_k
    )

    assert validated.top_k == top_k


@pytest.mark.parametrize("top_k", [0, MAX_RETRIEVAL_TOP_K + 1])
def test_top_k_outside_existing_bounds_is_rejected(top_k: int) -> None:
    with pytest.raises(ValidationError):
        SearchCandidateEvidenceInput(requirement=requirement(), profile=profile(), top_k=top_k)


def test_retriever_errors_are_not_swallowed() -> None:
    error = EmbeddingProviderError("controlled retrieval dependency failure")
    tool = SearchCandidateEvidenceTool(StubRetriever(error=error))

    with pytest.raises(EmbeddingProviderError) as error_info:
        tool.execute(SearchCandidateEvidenceInput(requirement=requirement(), profile=profile()))

    assert error_info.value is error
