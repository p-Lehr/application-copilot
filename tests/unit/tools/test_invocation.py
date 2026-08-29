from typing import cast

import pytest
from pydantic import BaseModel, Field

from application_agent.errors import (
    ToolInputValidationError,
    ToolOutputValidationError,
    UnknownToolError,
)
from application_agent.tools import Tool, ToolRegistry


class ExampleInput(BaseModel):
    value: int = Field(ge=1)


class ExampleOutput(BaseModel):
    doubled: int


class RecordingTool:
    name = "recording_tool"
    description = "Double a validated integer."
    input_model = ExampleInput
    output_model = ExampleOutput

    def __init__(self) -> None:
        self.calls: list[ExampleInput] = []

    def execute(self, tool_input: ExampleInput) -> ExampleOutput:
        self.calls.append(tool_input)
        return ExampleOutput(doubled=tool_input.value * 2)


class InvalidOutputTool:
    name = "invalid_output_tool"
    description = "Return an invalid output for boundary testing."
    input_model = ExampleInput
    output_model = ExampleOutput

    def execute(self, tool_input: ExampleInput) -> ExampleOutput:
        return cast(ExampleOutput, "not a declared output")


def test_invoke_validates_raw_arguments_and_preserves_correct_output() -> None:
    tool = RecordingTool()
    registry = ToolRegistry()
    registry.register(tool)

    output = registry.invoke("recording_tool", {"value": 3})

    assert isinstance(output, ExampleOutput)
    assert output.doubled == 6
    assert len(tool.calls) == 1
    assert isinstance(tool.calls[0], ExampleInput)
    assert tool.calls[0].value == 3


@pytest.mark.parametrize("arguments", [{}, {"value": 0}, {"value": "invalid"}])
def test_invalid_input_is_rejected_before_execute(arguments: dict[str, object]) -> None:
    tool = RecordingTool()
    registry = ToolRegistry()
    registry.register(tool)

    with pytest.raises(ToolInputValidationError) as error_info:
        registry.invoke("recording_tool", arguments)

    assert tool.calls == []
    assert error_info.value.__cause__ is not None


def test_input_error_does_not_expose_sensitive_payload() -> None:
    registry = ToolRegistry()
    registry.register(RecordingTool())
    secret = "highly-sensitive-profile-and-job-content"

    with pytest.raises(ToolInputValidationError) as error_info:
        registry.invoke("recording_tool", {"value": secret})

    assert secret not in str(error_info.value)
    assert str(error_info.value) == "Invalid input for tool 'recording_tool'"


def test_extra_values_follow_existing_pydantic_default_and_are_ignored() -> None:
    tool = RecordingTool()
    registry = ToolRegistry()
    registry.register(tool)

    output = registry.invoke("recording_tool", {"value": 2, "unknown": "ignored"})

    assert output == ExampleOutput(doubled=4)
    assert tool.calls[0].model_dump() == {"value": 2}


def test_invalid_tool_output_is_rejected_with_exception_chain() -> None:
    registry = ToolRegistry()
    registry.register(InvalidOutputTool())

    with pytest.raises(ToolOutputValidationError) as error_info:
        registry.invoke("invalid_output_tool", {"value": 1})

    assert error_info.value.__cause__ is not None


def test_unknown_names_and_unregistered_callables_are_not_executable() -> None:
    registry = ToolRegistry()

    with pytest.raises(UnknownToolError):
        registry.invoke("application_agent.scoring.FitScorer", {})
    with pytest.raises(UnknownToolError):
        registry.invoke("builtins.eval", {"value": "1 + 1"})


def test_correct_output_instance_remains_unchanged() -> None:
    expected = ExampleOutput(doubled=8)

    class IdentityTool:
        name = "identity_tool"
        description = "Return a prebuilt output."
        input_model = ExampleInput
        output_model = ExampleOutput

        def execute(self, tool_input: ExampleInput) -> ExampleOutput:
            return expected

    registry = ToolRegistry()
    registry.register(cast(Tool[ExampleInput, ExampleOutput], IdentityTool()))

    assert registry.invoke("identity_tool", {"value": 4}) is expected
