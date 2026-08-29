import pytest
from pydantic import BaseModel, ValidationError

from application_agent.domain.enums import RequirementCategory
from application_agent.domain.models import HumanReviewRequest
from application_agent.tools import (
    RequestHumanReviewInput,
    RequestHumanReviewTool,
    ToolRegistry,
)


def test_tool_contract_and_registry_schema_definition() -> None:
    tool = RequestHumanReviewTool()
    registry = ToolRegistry()
    registry.register(tool)

    assert tool.name == "request_human_review"
    assert issubclass(tool.input_model, BaseModel)
    assert issubclass(tool.output_model, BaseModel)
    definition = registry.definitions()[0]
    assert definition.input_schema == tool.input_model.model_json_schema()
    assert definition.output_schema == tool.output_model.model_json_schema()


def test_creates_typed_review_request_and_preserves_controlled_category() -> None:
    tool_input = RequestHumanReviewInput(
        requirement_id="req-1",
        category=RequirementCategory.TECHNOLOGY,
        reason="Evidence is conflicting and needs confirmation.",
    )

    output = RequestHumanReviewTool().execute(tool_input)

    assert isinstance(output.review_request, HumanReviewRequest)
    assert output.review_request.requirement_id == tool_input.requirement_id
    assert output.review_request.category is RequirementCategory.TECHNOLOGY
    assert output.review_request.reason == tool_input.reason


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("requirement_id", ""),
        ("requirement_id", "   "),
        ("reason", ""),
        ("reason", "\n\t"),
        ("reason", "x" * 501),
    ],
)
def test_invalid_required_values_are_rejected(field: str, value: str) -> None:
    data = {
        "requirement_id": "req-1",
        "category": RequirementCategory.EXPERIENCE,
        "reason": "Needs human confirmation",
    }
    data[field] = value

    with pytest.raises(ValidationError):
        RequestHumanReviewInput.model_validate(data)


def test_input_surface_has_no_side_effect_or_sensitive_parameters() -> None:
    fields = set(RequestHumanReviewInput.model_fields)

    assert fields == {"requirement_id", "category", "reason"}
    assert fields.isdisjoint(
        {
            "agent_state",
            "requirement_match",
            "claim_validation",
            "file_path",
            "sql",
            "connection_string",
            "recipient",
            "message",
        }
    )
