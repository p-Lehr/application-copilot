from typing import cast

import pytest
from pydantic import BaseModel, ValidationError

from application_agent.domain.enums import RequirementCategory, RequirementObligation
from application_agent.domain.models import JobAdvertisement, JobRequirement
from application_agent.errors import InvalidStructuredOutputError
from application_agent.tools import (
    ParseJobAdvertisementInput,
    ParseJobAdvertisementOutput,
    ParseJobAdvertisementTool,
    Tool,
    ToolRegistry,
)


def requirement(requirement_id: str) -> JobRequirement:
    return JobRequirement(
        requirement_id=requirement_id,
        description=f"Requirement {requirement_id}",
        normalized_name=requirement_id,
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text=f"Source {requirement_id}",
    )


def advertisement() -> JobAdvertisement:
    return JobAdvertisement(
        job_id="job-1",
        title="Engineer",
        company="Example GmbH",
        raw_text="Python and SQL required",
        source="provided_text",
        parsed_requirements=[requirement("req-1"), requirement("req-2")],
        metadata={"parser_strategy": "stub"},
    )


class StubParser:
    def __init__(
        self,
        result: JobAdvertisement | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[str, str, str]] = []

    def parse(
        self,
        job_text: str,
        *,
        job_id: str = "parsed_job",
        source: str = "provided_text",
    ) -> JobAdvertisement:
        self.calls.append((job_text, job_id, source))
        if self.error is not None:
            raise self.error
        if self.result is None:
            raise AssertionError("StubParser requires a result")
        return self.result


def test_tool_contract_and_registry_schema_definition() -> None:
    tool = ParseJobAdvertisementTool(StubParser(advertisement()))
    typed_tool = cast(Tool[ParseJobAdvertisementInput, ParseJobAdvertisementOutput], tool)
    registry = ToolRegistry()
    registry.register(tool)

    assert typed_tool.name == "parse_job_advertisement"
    assert issubclass(typed_tool.input_model, BaseModel)
    assert issubclass(typed_tool.output_model, BaseModel)
    definition = registry.definitions()[0]
    assert definition.input_schema == typed_tool.input_model.model_json_schema()
    assert definition.output_schema == typed_tool.output_model.model_json_schema()


def test_tool_delegates_once_and_preserves_multiple_requirements() -> None:
    expected = advertisement()
    parser = StubParser(expected)
    tool = ParseJobAdvertisementTool(parser)

    output = tool.execute(
        ParseJobAdvertisementInput(job_id="job-1", job_text="Python and SQL required")
    )

    assert parser.calls == [("Python and SQL required", "job-1", "provided_text")]
    assert output.job_advertisement is expected
    assert output.job_advertisement.parsed_requirements == expected.parsed_requirements
    assert len(output.job_advertisement.parsed_requirements) == 2


@pytest.mark.parametrize("job_text", ["", "   ", "\n\t"])
def test_empty_job_text_is_rejected_by_pydantic(job_text: str) -> None:
    with pytest.raises(ValidationError):
        ParseJobAdvertisementInput(job_id="job-1", job_text=job_text)


def test_parser_errors_are_not_swallowed() -> None:
    error = InvalidStructuredOutputError("controlled parser failure")
    tool = ParseJobAdvertisementTool(StubParser(error=error))

    with pytest.raises(InvalidStructuredOutputError) as error_info:
        tool.execute(ParseJobAdvertisementInput(job_id="job-1", job_text="Job text"))

    assert error_info.value is error
