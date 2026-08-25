"""Manually parse a local job advertisement with the configured Ollama provider."""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from application_agent.adapters.llm.ollama_provider import OllamaLLMProvider
from application_agent.config import Settings
from application_agent.errors import InvalidStructuredOutputError, LLMProviderError
from application_agent.requirement_parser import RequirementParser

MAX_DEBUG_VALUE_LENGTH = 300


def parse_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        description="Parse a local job advertisement with Ollama."
    )
    argument_parser.add_argument("job_file", type=Path, help="Path to a UTF-8 .txt file")
    return argument_parser.parse_args()


def print_list(values: list[str]) -> str:
    return ", ".join(values) if values else "-"


def _short_repr(value: Any) -> str:
    rendered = repr(value)
    if len(rendered) <= MAX_DEBUG_VALUE_LENGTH:
        return rendered
    return f"{rendered[:MAX_DEBUG_VALUE_LENGTH]}..."


def print_validation_cause(error: InvalidStructuredOutputError) -> None:
    """Print Pydantic details for this local manual integration test."""
    cause = error.__cause__
    if not isinstance(cause, ValidationError):
        return

    print("Pydantic-Validierungsfehler:", file=sys.stderr)
    for detail in cause.errors(include_url=False):
        location = ".".join(str(part) for part in detail["loc"])
        print(f"  Feld: {location or '<Ausgabe>'}", file=sys.stderr)
        print(f"  Erwartung/Problem: {detail['msg']}", file=sys.stderr)
        print(f"  Fehlertyp: {detail['type']}", file=sys.stderr)
        print(f"  Erhaltener Wert: {_short_repr(detail.get('input'))}", file=sys.stderr)


def main() -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(encoding="utf-8")
    arguments = parse_arguments()

    try:
        job_text = arguments.job_file.read_text(encoding="utf-8")
        settings = Settings()
        parser = RequirementParser(
            OllamaLLMProvider(settings), batch_size=settings.requirement_parser_batch_size
        )
        job = parser.parse(
            job_text,
            job_id=arguments.job_file.stem,
            source=str(arguments.job_file),
        )
    except InvalidStructuredOutputError as error:
        print(f"Parsing fehlgeschlagen: {error}", file=sys.stderr)
        print_validation_cause(error)
        return 1
    except (OSError, UnicodeError, ValueError, LLMProviderError) as error:
        print(f"Parsing fehlgeschlagen: {error}", file=sys.stderr)
        return 1

    print(f"Jobtitel: {job.title}")
    print(f"Unternehmen: {job.company}")
    print(f"Anzahl Anforderungen: {len(job.parsed_requirements)}")

    segment_ids = job.metadata.get("source_segment_ids", [])
    for index, requirement in enumerate(job.parsed_requirements):
        segment_id = segment_ids[index] if isinstance(segment_ids, list) else "-"
        print(f"\n[{requirement.requirement_id}]")
        print(f"source_segment_id: {segment_id}")
        print(f"description: {requirement.description}")
        print(f"normalized_name: {requirement.normalized_name}")
        print(f"category: {requirement.category.value}")
        print(f"obligation: {requirement.obligation.value}")
        print(f"importance: {requirement.importance}")
        print(f"source_text: {requirement.source_text}")
        required_years = requirement.required_years
        print(f"required_years: {required_years if required_years is not None else '-'}")
        print(f"mentioned_technologies: {print_list(requirement.mentioned_technologies)}")
        print(f"constraints: {print_list(requirement.constraints)}")
        print(f"ambiguity_notes: {print_list(requirement.ambiguity_notes)}")

    ambiguities = job.metadata.get("ambiguities", [])
    formatted_ambiguities = print_list(ambiguities) if isinstance(ambiguities, list) else "-"
    print(f"\nGlobale Unklarheiten: {formatted_ambiguities}")
    prompt_version = job.metadata.get("prompt_version")
    if prompt_version is not None:
        print(f"Prompt-Version: {prompt_version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
