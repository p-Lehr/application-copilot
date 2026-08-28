"""Two-stage, batched application service for job requirement extraction."""

from collections.abc import Iterable
from time import perf_counter
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, ValidationError

from application_agent.domain.enums import RequirementCategory, RequirementObligation
from application_agent.domain.models import JobAdvertisement, JobRequirement
from application_agent.domain.models.types import Ratio, YearsExperience
from application_agent.errors import InvalidStructuredOutputError, NoRequirementsExtractedError
from application_agent.observability import bound_context, get_logger
from application_agent.ports.llm_provider import LLMProvider
from application_agent.prompts.atomic_requirement_extraction import (
    ATOMIC_REQUIREMENT_EXTRACTION_SYSTEM_PROMPT,
    build_atomic_requirement_extraction_user_prompt,
)
from application_agent.prompts.atomic_requirement_extraction import (
    PROMPT_VERSION as ATOMIC_PROMPT_VERSION,
)
from application_agent.prompts.requirement_source_extraction import (
    PROMPT_VERSION as SOURCE_PROMPT_VERSION,
)
from application_agent.prompts.requirement_source_extraction import (
    REQUIREMENT_SOURCE_EXTRACTION_SYSTEM_PROMPT,
    build_requirement_source_extraction_user_prompt,
)

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

PARSER_STRATEGY = "two-stage-batched-v1"
DEFAULT_BATCH_SIZE = 5
logger = get_logger(__name__)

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


class RequirementSourceExtractionResult(BaseModel):
    """Small Stage-1 response describing requirement-bearing sources."""

    title: NonEmptyStr
    company: NonEmptyStr | None = None
    source_segment_ids: list[NonEmptyStr] = Field(default_factory=list)


class AtomicRequirementDraft(BaseModel):
    """Stage-2 requirement data before deterministic provenance and ID assignment."""

    description: NonEmptyStr
    source_segment_id: NonEmptyStr
    normalized_name: NonEmptyStr
    category: RequirementCategory
    obligation: RequirementObligation
    importance: Ratio | None = None
    required_years: YearsExperience | None = None
    mentioned_technologies: list[NonEmptyStr] = Field(default_factory=list)
    constraints: list[NonEmptyStr] = Field(default_factory=list)
    ambiguity_notes: list[NonEmptyStr] = Field(default_factory=list)


class AtomicRequirementExtractionResult(BaseModel):
    """Transport schema for one Stage-2 batch."""

    requirements: list[AtomicRequirementDraft] = Field(default_factory=list)


def segment_job_text(job_text: str) -> list[SourceSegment]:
    """Create stable segments from non-empty original lines."""
    return [
        SourceSegment(segment_id=f"seg_{index:03d}", text=line.strip())
        for index, line in enumerate(
            (line for line in job_text.splitlines() if line.strip()),
            start=1,
        )
    ]


def _chunks(items: list[SourceSegment], size: int) -> Iterable[list[SourceSegment]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _dedupe_key(requirement: AtomicRequirementDraft) -> tuple[str, str]:
    return (
        " ".join(requirement.description.casefold().split()),
        " ".join(requirement.normalized_name.casefold().split()),
    )


def _conservative_dedupe(
    requirements: list[AtomicRequirementDraft],
) -> list[AtomicRequirementDraft]:
    seen: set[tuple[str, str]] = set()
    unique: list[AtomicRequirementDraft] = []
    for requirement in requirements:
        key = _dedupe_key(requirement)
        if key in seen:
            continue
        seen.add(key)
        unique.append(requirement)
    return unique


class RequirementParser:
    """Convert an advertisement using source discovery and batched atomization."""

    def __init__(self, llm_provider: LLMProvider, batch_size: int = DEFAULT_BATCH_SIZE) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._llm_provider = llm_provider
        self._batch_size = batch_size

    def parse(
        self,
        job_text: str,
        *,
        job_id: str = "parsed_job",
        source: str = "provided_text",
    ) -> JobAdvertisement:
        """Parse one complete job advertisement through the two-stage pipeline."""
        if not job_text.strip():
            raise ValueError("job_text must not be empty")

        started_at = perf_counter()
        with bound_context(job_id=job_id):
            logger.info("requirement_parser.started", parser_strategy=PARSER_STRATEGY)
            try:
                result = self._parse(job_text, job_id=job_id, source=source)
            except Exception as error:
                logger.error(
                    "requirement_parser.failed",
                    parser_strategy=PARSER_STRATEGY,
                    error_type=type(error).__name__,
                    duration_ms=round((perf_counter() - started_at) * 1000, 3),
                )
                raise
            logger.info(
                "requirement_parser.completed",
                parser_strategy=PARSER_STRATEGY,
                requirement_count=len(result.parsed_requirements),
                duration_ms=round((perf_counter() - started_at) * 1000, 3),
            )
            return result

    def _parse(self, job_text: str, *, job_id: str, source: str) -> JobAdvertisement:
        segments = segment_job_text(job_text)
        segments_by_id = {segment.segment_id: segment for segment in segments}
        try:
            discovered = self._extract_sources(segments)
            unknown_source_ids = sorted(
                set(discovered.source_segment_ids).difference(segments_by_id)
            )
            if unknown_source_ids:
                raise InvalidStructuredOutputError(
                    "Source extraction referenced unknown source segment IDs: "
                    + ", ".join(unknown_source_ids)
                )

            relevant_ids = set(discovered.source_segment_ids)
            relevant_segments = [
                segment for segment in segments if segment.segment_id in relevant_ids
            ]
            if not relevant_segments:
                raise NoRequirementsExtractedError(
                    f"No requirements were extracted for job {job_id}"
                )

            drafts = self._extract_atomic_requirements(relevant_segments)
            if not drafts:
                raise NoRequirementsExtractedError(
                    f"No requirements were extracted for job {job_id}"
                )

            source_order = {
                segment.segment_id: index for index, segment in enumerate(relevant_segments)
            }
            drafts.sort(key=lambda requirement: source_order[requirement.source_segment_id])
            drafts = _conservative_dedupe(drafts)
            requirements = self._build_requirements(drafts, segments_by_id)

            return JobAdvertisement(
                job_id=job_id,
                title=discovered.title,
                company=discovered.company or "Nicht angegeben",
                raw_text=job_text,
                source=source,
                parsed_requirements=requirements,
                metadata={
                    "ambiguities": [],
                    "company_recognized": discovered.company is not None,
                    "prompt_version": ATOMIC_PROMPT_VERSION,
                    "parser_strategy": PARSER_STRATEGY,
                    "source_prompt_version": SOURCE_PROMPT_VERSION,
                    "atomic_prompt_version": ATOMIC_PROMPT_VERSION,
                    "requirement_parser_batch_size": self._batch_size,
                    "source_segment_ids": [draft.source_segment_id for draft in drafts],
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

    def _extract_sources(self, segments: list[SourceSegment]) -> RequirementSourceExtractionResult:
        return self._llm_provider.generate_structured(
            system_prompt=REQUIREMENT_SOURCE_EXTRACTION_SYSTEM_PROMPT,
            user_prompt=build_requirement_source_extraction_user_prompt(
                [(segment.segment_id, segment.text) for segment in segments]
            ),
            output_schema=RequirementSourceExtractionResult,
        )

    def _extract_atomic_requirements(
        self, relevant_segments: list[SourceSegment]
    ) -> list[AtomicRequirementDraft]:
        drafts: list[AtomicRequirementDraft] = []
        for batch in _chunks(relevant_segments, self._batch_size):
            batch_ids = {segment.segment_id for segment in batch}
            extracted = self._llm_provider.generate_structured(
                system_prompt=ATOMIC_REQUIREMENT_EXTRACTION_SYSTEM_PROMPT,
                user_prompt=build_atomic_requirement_extraction_user_prompt(
                    [(segment.segment_id, segment.text) for segment in batch]
                ),
                output_schema=AtomicRequirementExtractionResult,
            )
            unknown_ids = sorted(
                {
                    requirement.source_segment_id
                    for requirement in extracted.requirements
                    if requirement.source_segment_id not in batch_ids
                }
            )
            if unknown_ids:
                raise InvalidStructuredOutputError(
                    "Atomic requirement extraction referenced source segment IDs outside "
                    f"the current batch: {', '.join(unknown_ids)}"
                )
            drafts.extend(extracted.requirements)
        return drafts

    @staticmethod
    def _build_requirements(
        drafts: list[AtomicRequirementDraft],
        segments_by_id: dict[str, SourceSegment],
    ) -> list[JobRequirement]:
        requirements: list[JobRequirement] = []
        for index, draft in enumerate(drafts, start=1):
            obligation = (
                RequirementObligation.RESPONSIBILITY
                if draft.category is RequirementCategory.RESPONSIBILITY
                else draft.obligation
            )
            requirements.append(
                JobRequirement(
                    requirement_id=f"req_{index:03d}",
                    description=draft.description,
                    normalized_name=draft.normalized_name,
                    category=draft.category,
                    obligation=obligation,
                    importance=IMPORTANCE_BY_OBLIGATION[obligation],
                    source_text=segments_by_id[draft.source_segment_id].text,
                    required_years=draft.required_years,
                    mentioned_technologies=draft.mentioned_technologies,
                    constraints=draft.constraints,
                    ambiguity_notes=draft.ambiguity_notes,
                )
            )
        return requirements
