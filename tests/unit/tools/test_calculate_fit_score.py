from typing import cast

import pytest
from pydantic import BaseModel, ValidationError

from application_agent.domain.enums import (
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import FitScore, JobRequirement, RequirementMatch
from application_agent.tools import (
    CalculateFitScoreInput,
    CalculateFitScoreOutput,
    CalculateFitScoreTool,
    Tool,
)


def requirement() -> JobRequirement:
    return JobRequirement(
        requirement_id="req-1",
        description="Python",
        normalized_name="python",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="Python required",
    )


def match() -> RequirementMatch:
    return RequirementMatch(
        requirement_id="req-1",
        status=VerificationStatus.VERIFIED,
        evidence_ids=["evidence-1"],
        confidence=1.0,
        explanation="Direct evidence",
    )


class StubFitScorer:
    def __init__(self, result: FitScore) -> None:
        self.result = result
        self.calls: list[tuple[list[JobRequirement], list[RequirementMatch]]] = []

    def score(
        self,
        requirements: list[JobRequirement],
        matches: list[RequirementMatch],
    ) -> FitScore:
        self.calls.append((requirements, matches))
        return self.result


def score() -> FitScore:
    return FitScore(
        total_score=12.5,
        technical_score=10.0,
        experience_score=20.0,
        responsibility_score=30.0,
        preference_score=0.0,
        constraint_score=0.0,
        calculation_details={"source": "stub"},
    )


def test_tool_contract_and_pydantic_schemas() -> None:
    tool = CalculateFitScoreTool(StubFitScorer(score()))
    typed_tool = cast(Tool[CalculateFitScoreInput, CalculateFitScoreOutput], tool)

    assert typed_tool.name == "calculate_fit_score"
    assert issubclass(typed_tool.input_model, BaseModel)
    assert issubclass(typed_tool.output_model, BaseModel)
    assert typed_tool.input_model.model_json_schema()["type"] == "object"
    assert typed_tool.output_model.model_json_schema()["type"] == "object"


def test_tool_delegates_and_preserves_scorer_result() -> None:
    expected = score()
    scorer = StubFitScorer(expected)
    tool = CalculateFitScoreTool(scorer)
    tool_input = CalculateFitScoreInput(requirements=[requirement()], matches=[match()])

    output = tool.execute(tool_input)

    assert scorer.calls == [(tool_input.requirements, tool_input.matches)]
    assert output.fit_score is expected


def test_invalid_input_is_rejected_by_pydantic() -> None:
    with pytest.raises(ValidationError):
        CalculateFitScoreInput.model_validate(
            {"requirements": [{"requirement_id": ""}], "matches": "not-a-list"}
        )
