"""Evaluate explicitly selected current cases with both unchanged workflows."""

import argparse
import sys
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.persistence.database import create_db_engine
from application_agent.adapters.persistence.models import EvidenceEmbeddingModel, EvidenceItemModel
from application_agent.config import Settings
from application_agent.domain.models import CandidateProfile
from application_agent.evaluation.agent_runner import (
    build_evaluation_metadata,
    evaluate_paired_agent,
    stable_hash,
)
from application_agent.evaluation.agent_runtime import build_evaluation_runtime
from application_agent.evaluation.loader import load_system_evaluation_cases
from application_agent.evaluation.models import SystemEvaluationCase
from application_agent.observability import configure_logging

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-id", action="append", required=True, help="Repeat for each selected case"
    )
    parser.add_argument(
        "--source-cases",
        type=Path,
        default=PROJECT_ROOT / "data/evaluations/system/cases",
    )
    parser.add_argument("--profile", type=Path)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "data/evaluations/agent/paired_results.json"
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def select_cases(cases: list[SystemEvaluationCase], ids: list[str]) -> list[SystemEvaluationCase]:
    by_id = {case.case_id: case for case in cases}
    if len(ids) != len(set(ids)) or len(by_id) != len(cases):
        raise ValueError("Duplicate case IDs")
    if set(ids) - set(by_id):
        raise ValueError("Unknown case ID")
    return [by_id[case_id] for case_id in ids]


def retrieval_snapshot_hash(factory: sessionmaker[Session], profile_id: str, model: str) -> str:
    """Hash exactly the evidence identities/vectors used by pgvector; never serialize them."""
    statement = (
        select(EvidenceItemModel.evidence_id, EvidenceEmbeddingModel.embedding)
        .join(
            EvidenceEmbeddingModel, EvidenceEmbeddingModel.evidence_item_id == EvidenceItemModel.id
        )
        .where(
            EvidenceItemModel.profile.has(profile_id=profile_id),
            EvidenceEmbeddingModel.model_name == model,
        )
        .order_by(EvidenceItemModel.evidence_id)
    )
    with factory() as session:
        rows = session.execute(statement).all()
    return stable_hash(
        [(evidence_id, [float(value) for value in vector]) for evidence_id, vector in rows]
    )


def evaluation_code_hash(root: Path) -> str:
    paths = sorted((root / "src/application_agent").rglob("*.py"))
    paths.extend([root / "scripts/evaluate_agent.py", root / "pyproject.toml"])
    return stable_hash(
        [
            (path.relative_to(root).as_posix(), stable_hash(path.read_text(encoding="utf-8")))
            for path in paths
        ]
    )


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    try:
        settings = Settings()
        if not settings.database_url:
            raise ValueError("DATABASE_URL is required for hybrid retrieval")
        if settings.llm_provider != "ollama":
            raise ValueError("Evaluation production composition requires Ollama")
        cases = select_cases(
            load_system_evaluation_cases(arguments.source_cases), arguments.case_id
        )
        profile_path = arguments.profile or settings.candidate_profile_path
        profile = CandidateProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
        configure_logging(level=settings.log_level, console=settings.log_console)
        engine = create_db_engine(settings.database_url)
        try:
            # One stable DB snapshot across both workflows and all selected cases.
            # Per-retrieval sessions join this transaction through savepoints.
            with (
                engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection,
                connection.begin(),
            ):
                connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                factory = sessionmaker(
                    bind=connection,
                    autoflush=False,
                    expire_on_commit=False,
                    join_transaction_mode="create_savepoint",
                )
                metadata = build_evaluation_metadata(
                    cases,
                    profile,
                    settings,
                    retrieval_snapshot_hash=retrieval_snapshot_hash(
                        factory, profile.profile_id, settings.ollama_embedding_model
                    ),
                    code_hash=evaluation_code_hash(PROJECT_ROOT),
                )
                run = evaluate_paired_agent(
                    cases,
                    profile,
                    metadata,
                    lambda: build_evaluation_runtime(settings, factory, profile),
                    arguments.output,
                    resume=arguments.resume,
                )
        finally:
            engine.dispose()
    except Exception as error:
        # Provider/DB exceptions may embed credentials or input text; persist/print classes only.
        print(f"Agent evaluation aborted: {type(error).__name__}", file=sys.stderr)
        return 1
    comparable = sum(
        case.comparison is not None and case.comparison.comparable for case in run.cases
    )
    print(f"Cases: {len(run.cases)}; comparable pairs: {comparable}")
    print(f"Persistence: {run.metadata.persistence_mode}")
    print(f"Saved: {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
