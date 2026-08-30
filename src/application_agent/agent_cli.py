"""Safe CLI implementation for a local production controlled-agent run."""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from time import perf_counter

from application_agent.adapters.persistence.database import (
    create_db_engine,
    create_session_factory,
)
from application_agent.application import AgentRunResult
from application_agent.composition import build_production_agent
from application_agent.config import Settings
from application_agent.observability import configure_logging


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one controlled agent analysis with local production dependencies."
    )
    parser.add_argument("job_file", type=Path, help="Path to a UTF-8 job advertisement")
    parser.add_argument("--profile-id", required=True, help="Persisted candidate profile ID")
    parser.add_argument("--job-id", help="Job ID; defaults to the input filename stem")
    return parser.parse_args(argv)


def result_summary(result: AgentRunResult, *, duration_seconds: float) -> tuple[str, ...]:
    report = result.state.final_report
    retry_count = sum(result.state.repeated_tool_calls.values())
    return (
        f"AgentPhase: {result.state.phase.value}",
        f"Requirements: {len(result.state.parsed_requirements)}",
        f"Tool calls: {result.state.tool_call_count}",
        f"Retries: {retry_count}",
        f"Fit score: {report.fit_score.total_score if report is not None else '-'}",
        f"Recommendation: {report.recommendation.value if report is not None else '-'}",
        f"Human reviews: {len(result.context.human_review_requests)}",
        f"Analysis ID: {result.context.analysis_id or '-'}",
        f"Duration seconds: {duration_seconds:.3f}",
    )


def main(argv: list[str] | None = None) -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(encoding="utf-8")
    arguments = parse_arguments(argv)
    settings = Settings()
    configure_logging(level=settings.log_level, console=settings.log_console)
    if not settings.database_url:
        print("Agent run failed: DatabaseUnavailableError", file=sys.stderr)
        return 1

    started_at = perf_counter()
    try:
        job_text = arguments.job_file.read_text(encoding="utf-8")
        factory = create_session_factory(create_db_engine(settings.database_url))
        result = build_production_agent(settings, factory).orchestrator.run(
            job_id=arguments.job_id or arguments.job_file.stem,
            profile_id=arguments.profile_id,
            job_text=job_text,
        )
    except Exception as error:
        print(f"Agent run failed: {type(error).__name__}", file=sys.stderr)
        return 1

    for line in result_summary(result, duration_seconds=perf_counter() - started_at):
        print(line)
    return 0 if result.state.phase.value != "FAILED" else 1
