"""Application service for LLM-backed job requirement extraction."""

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, ValidationError

from application_agent.domain.enums import RequirementCategory, RequirementObligation
from application_agent.domain.models import JobAdvertisement, JobRequirement
from application_agent.domain.models.types import YearsExperience
from application_agent.errors import InvalidStructuredOutputError
from application_agent.ports.llm_provider import LLMProvider
from application_agent.prompts.requirement_extraction import (
    PROMPT_VERSION,
    REQUIREMENT_EXTRACTION_SYSTEM_PROMPT,
    build_requirement_extraction_user_prompt,
)

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

IMPORTANCE_BY_OBLIGATION: dict[RequirementObligation, float] = {
    RequirementObligation.MUST: 1.0,
    RequirementObligation.STRONG_PREFERENCE: 0.75,
    RequirementObligation.PREFERENCE: 0.5,
    RequirementObligation.RESPONSIBILITY: 0.75,
    RequirementObligation.INFORMATIONAL: 0.25,
}


class SourceSegment(BaseModel):
    """A deterministic, addressable excerpt of the original advertisement."""

    segment_id: NonEmptyStr
    text: NonEmptyStr


class _ExtractedRequirement(BaseModel):
    """Semantic requirement data returned by the LLM."""

    description: NonEmptyStr
    source_segment_id: NonEmptyStr
    normalized_name: NonEmptyStr
    category: RequirementCategory
    obligation: RequirementObligation
    required_years: YearsExperience | None = None
    mentioned_technologies: list[NonEmptyStr] = Field(default_factory=list)
    constraints: list[NonEmptyStr] = Field(default_factory=list)
    ambiguity_notes: list[NonEmptyStr] = Field(default_factory=list)


class _RequirementExtractionOutput(BaseModel):
    """Transport schema for the single structured LLM response."""

    title: NonEmptyStr
    company: NonEmptyStr | None = None
    requirements: list[_ExtractedRequirement] = Field(default_factory=list)
    ambiguities: list[NonEmptyStr] = Field(default_factory=list)


def segment_job_text(job_text: str) -> list[SourceSegment]:
    """Create stable segments from non-empty original lines."""
    return [
        SourceSegment(segment_id=f"seg_{index:03d}", text=line.strip())
        for index, line in enumerate(
            (line for line in job_text.splitlines() if line.strip()),
            start=1,
        )
    ]


class RequirementParser:
    """Convert an unstructured advertisement into existing domain models."""

    def __init__(self, llm_provider: LLMProvider) -> None:
        self._llm_provider = llm_provider

    def parse(
        self,
        job_text: str,
        *,
        job_id: str = "parsed_job",
        source: str = "provided_text",
    ) -> JobAdvertisement:
        """Parse one complete job advertisement with one provider call."""
        if not job_text.strip():
            raise ValueError("job_text must not be empty")

        segments = segment_job_text(job_text)
        segments_by_id = {segment.segment_id: segment for segment in segments}
        try:
            extracted = self._llm_provider.generate_structured(
                system_prompt=REQUIREMENT_EXTRACTION_SYSTEM_PROMPT,
                user_prompt=build_requirement_extraction_user_prompt(
                    [(segment.segment_id, segment.text) for segment in segments]
                ),
                output_schema=_RequirementExtractionOutput,
            )
            unknown_ids = sorted(
                {
                    requirement.source_segment_id
                    for requirement in extracted.requirements
                    if requirement.source_segment_id not in segments_by_id
                }
            )
            if unknown_ids:
                raise InvalidStructuredOutputError(
                    "Requirement extraction referenced unknown source segment IDs: "
                    + ", ".join(unknown_ids)
                )

            requirements = [
                JobRequirement(
                    requirement_id=f"req_{index:03d}",
                    description=requirement.description,
                    normalized_name=requirement.normalized_name,
                    category=requirement.category,
                    obligation=(
                        RequirementObligation.RESPONSIBILITY
                        if requirement.category is RequirementCategory.RESPONSIBILITY
                        else requirement.obligation
                    ),
                    importance=IMPORTANCE_BY_OBLIGATION[
                        RequirementObligation.RESPONSIBILITY
                        if requirement.category is RequirementCategory.RESPONSIBILITY
                        else requirement.obligation
                    ],
                    source_text=segments_by_id[requirement.source_segment_id].text,
                    required_years=requirement.required_years,
                    mentioned_technologies=requirement.mentioned_technologies,
                    constraints=requirement.constraints,
                    ambiguity_notes=requirement.ambiguity_notes,
                )
                for index, requirement in enumerate(extracted.requirements, start=1)
            ]
            return JobAdvertisement(
                job_id=job_id,
                title=extracted.title,
                company=extracted.company or "Nicht angegeben",
                raw_text=job_text,
                source=source,
                parsed_requirements=requirements,
                metadata={
                    "ambiguities": list(extracted.ambiguities),
                    "company_recognized": extracted.company is not None,
                    "prompt_version": PROMPT_VERSION,
                    "source_segment_ids": [
                        requirement.source_segment_id for requirement in extracted.requirements
                    ],
                },
            )
        except InvalidStructuredOutputError as error:
            raise InvalidStructuredOutputError(
                f"stage=requirement_parser job_id={job_id}: {error}",
                diagnostics=error.diagnostics,
            ) from error
        except ValidationError as error:
            raise InvalidStructuredOutputError(
                f"stage=requirement_parser job_id={job_id}: "
                "The requirement extraction output could not be validated"
            ) from error
