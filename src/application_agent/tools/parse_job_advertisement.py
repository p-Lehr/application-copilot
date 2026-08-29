"""Tool adapter for the existing job requirement parser."""

from typing import Protocol

from pydantic import BaseModel

from application_agent.domain.models import JobAdvertisement
from application_agent.domain.models.types import NonEmptyStr


class JobAdvertisementParser(Protocol):
    """Narrow dependency required by the tool adapter."""

    def parse(
        self,
        job_text: str,
        *,
        job_id: str = "parsed_job",
        source: str = "provided_text",
    ) -> JobAdvertisement: ...


class ParseJobAdvertisementInput(BaseModel):
    job_id: NonEmptyStr
    job_text: NonEmptyStr


class ParseJobAdvertisementOutput(BaseModel):
    job_advertisement: JobAdvertisement


class ParseJobAdvertisementTool:
    """Validate the tool boundary and delegate all parsing to RequirementParser."""

    name = "parse_job_advertisement"
    description = "Extract structured requirements from a job advertisement text."
    input_model = ParseJobAdvertisementInput
    output_model = ParseJobAdvertisementOutput

    def __init__(self, parser: JobAdvertisementParser) -> None:
        self._parser = parser

    def execute(self, tool_input: ParseJobAdvertisementInput) -> ParseJobAdvertisementOutput:
        advertisement = self._parser.parse(tool_input.job_text, job_id=tool_input.job_id)
        return self.output_model(job_advertisement=advertisement)
