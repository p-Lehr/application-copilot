"""Run the production requirement parser against all system ground-truth cases."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from application_agent.adapters.llm.ollama_provider import OllamaLLMProvider
from application_agent.config import Settings
from application_agent.evaluation import (
    load_system_evaluation_cases,
    run_requirement_parser_evaluation,
    save_requirement_parser_evaluation_run,
    select_system_evaluation_cases,
)
from application_agent.requirement_parser import RequirementParser

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASES_DIRECTORY = PROJECT_ROOT / "data" / "evaluations" / "system" / "cases"
RESULTS_DIRECTORY = PROJECT_ROOT / "data" / "evaluations" / "system" / "results"


def parse_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        description="Evaluate the production requirement parser against system ground truth."
    )
    argument_parser.add_argument(
        "--case-id",
        help="Run only one case, for example eval_job_001.",
    )
    return argument_parser.parse_args()


def format_metric(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "nicht verfügbar"


def main() -> int:
    arguments = parse_arguments()
    settings = Settings()
    if settings.llm_provider.casefold() != "ollama":
        print(
            f"Nicht unterstützter konfigurierter LLM-Provider: {settings.llm_provider}",
            file=sys.stderr,
        )
        return 1

    try:
        cases = select_system_evaluation_cases(
            load_system_evaluation_cases(CASES_DIRECTORY),
            arguments.case_id,
        )
        parser = RequirementParser(
            OllamaLLMProvider(settings), batch_size=settings.requirement_parser_batch_size
        )
        run = run_requirement_parser_evaluation(
            cases,
            parser,
            provider=settings.llm_provider,
            model=settings.ollama_model,
            temperature=settings.ollama_temperature,
        )
        output_path = save_requirement_parser_evaluation_run(run, RESULTS_DIRECTORY)
    except (OSError, UnicodeError, ValueError) as error:
        print(f"Requirement-Parser-Evaluation fehlgeschlagen: {error}", file=sys.stderr)
        return 1

    print(f"Evaluationslauf gespeichert: {output_path}")
    print(f"Cases: {run.number_of_cases}")
    print(f"Precision: {format_metric(run.aggregate_metrics.precision)}")
    print(f"Recall: {format_metric(run.aggregate_metrics.recall)}")
    print(f"F1: {format_metric(run.aggregate_metrics.f1)}")
    parser_failures = sum(case.parser_error is not None for case in run.cases)
    print(f"Parserfehler: {parser_failures}")
    for case in run.cases:
        if case.parser_error is None:
            continue
        print(
            f"[{case.case_id}] {case.parser_error.error_type}: {case.parser_error.message}",
            file=sys.stderr,
        )
        if case.parser_error.diagnostics is not None:
            print(
                "Sichere Diagnose: "
                + json.dumps(case.parser_error.diagnostics, ensure_ascii=False),
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
