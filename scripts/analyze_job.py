"""Manually run the complete core workflow against Ollama and local input files."""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from typing import cast

from pydantic import ValidationError

from application_agent.adapters.llm.ollama_provider import OllamaLLMProvider
from application_agent.adapters.retrieval import KeywordEvidenceRetriever
from application_agent.application import AnalyzeJobUseCase
from application_agent.claim_validator import ClaimValidator
from application_agent.config import Settings
from application_agent.domain.models import CandidateProfile, JobFitReport
from application_agent.errors import (
    AnalysisWorkflowError,
    EvidenceMatchingValidationError,
    FitScoringValidationError,
    LLMProviderError,
)
from application_agent.evidence_matcher import EvidenceMatcher
from application_agent.hard_blockers import HardBlockerEvaluator
from application_agent.recommendation_service import RecommendationService
from application_agent.requirement_parser import RequirementParser
from application_agent.scoring import FitScorer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = PROJECT_ROOT / "data" / "profiles" / "patrick_profile.json"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a UTF-8 job advertisement with the complete Ollama core workflow."
    )
    parser.add_argument("job_file", type=Path, help="Path to a UTF-8 job advertisement")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Also print the complete JobFitReport as formatted JSON",
    )
    return parser.parse_args()


def load_profile() -> CandidateProfile:
    return CandidateProfile.model_validate_json(PROFILE_PATH.read_text(encoding="utf-8"))


def build_use_case(settings: Settings) -> AnalyzeJobUseCase:
    llm_provider = OllamaLLMProvider(settings)
    return AnalyzeJobUseCase(
        requirement_parser=RequirementParser(
            llm_provider, batch_size=settings.requirement_parser_batch_size
        ),
        retrieval_provider=KeywordEvidenceRetriever(),
        evidence_matcher=EvidenceMatcher(llm_provider),
        claim_validator=ClaimValidator(),
        fit_scorer=FitScorer(),
        hard_blocker_evaluator=HardBlockerEvaluator(),
        recommendation_service=RecommendationService(),
    )


def print_blockers(label: str, value: object) -> None:
    print(f"{label}:")
    if not isinstance(value, list) or not value:
        print("  - keine")
        return
    for blocker in value:
        if isinstance(blocker, dict):
            blocker_type = blocker.get("blocker_type", "UNKNOWN")
            reason = blocker.get("reason", "Keine Begründung")
            requirement_id = blocker.get("requirement_id") or "-"
            print(f"  - [{blocker_type}] {reason} (Requirement: {requirement_id})")


def print_report(report: JobFitReport, *, include_json: bool) -> None:
    print(f"Jobtitel: {report.job.title}")
    print(f"Unternehmen: {report.job.company}")
    print(f"Anzahl extrahierter Requirements: {len(report.job.parsed_requirements)}")

    matches_by_id = {match.requirement_id: match for match in report.matches}
    for requirement in report.job.parsed_requirements:
        match = matches_by_id[requirement.requirement_id]
        evidence_ids = ", ".join(match.evidence_ids) if match.evidence_ids else "-"
        print(f"\n[{requirement.requirement_id}]")
        print(f"Beschreibung: {requirement.description}")
        print(f"Obligation: {requirement.obligation.value}")
        print(f"Match-Status: {match.status.value}")
        print(f"Evidence-IDs: {evidence_ids}")
        print(f"Confidence: {match.confidence:.2f}")
        print(f"Human Review: {match.human_review_required}")

    score = report.fit_score
    print("\nScores:")
    print(f"  Total: {score.total_score:.2f}")
    print(f"  Technical: {score.technical_score:.2f}")
    print(f"  Experience: {score.experience_score:.2f}")
    print(f"  Responsibility: {score.responsibility_score:.2f}")
    print(f"  Preference: {score.preference_score:.2f}")
    print(f"  Constraint: {score.constraint_score:.2f}")
    coverage = report.metadata.get("must_coverage")
    formatted_coverage = f"{coverage:.2f}" if isinstance(coverage, int | float) else "-"
    print(f"  MUST Coverage: {formatted_coverage}")

    print_blockers("Bestätigte Hard Blocker", report.metadata.get("confirmed_hard_blockers"))
    print_blockers("Ungeklärte Hard Blocker", report.metadata.get("unresolved_hard_blockers"))
    reasons = cast(list[object], report.metadata.get("recommendation_reasons", []))
    print(f"Finale Recommendation: {report.recommendation.value}")
    print("Recommendation-Gründe:")
    for reason in reasons:
        print(f"  - {reason}")
    print(f"Human Review notwendig: {report.metadata.get('human_review_required', False)}")

    if include_json:
        print("\nVollständiger JobFitReport (JSON):")
        print(report.model_dump_json(indent=2))


def main() -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(encoding="utf-8")
    arguments = parse_arguments()

    try:
        job_text = arguments.job_file.read_text(encoding="utf-8")
        profile = load_profile()
        report = build_use_case(Settings()).analyze(
            job_text=job_text,
            profile=profile,
            job_id=arguments.job_file.stem,
            source=str(arguments.job_file),
        )
    except (
        OSError,
        UnicodeError,
        ValidationError,
        LLMProviderError,
        AnalysisWorkflowError,
        EvidenceMatchingValidationError,
        FitScoringValidationError,
    ) as error:
        print(f"Analyse fehlgeschlagen ({type(error).__name__}): {error}", file=sys.stderr)
        return 1

    print_report(report, include_json=arguments.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
