from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from scripts import evaluate_agent
from tests.unit.application.test_agent_orchestrator import profile
from tests.unit.evaluation.test_full_system import source_case

from application_agent.config import Settings
from application_agent.evaluation.agent_runner import (
    PairedCaseResult,
    PairedEvaluationRun,
    stable_hash,
)


def test_explicit_repeated_case_selection() -> None:
    arguments = evaluate_agent.parse_arguments(
        [
            "--case-id",
            "eval_job_002",
            "--case-id",
            "eval_job_001",
            "--output",
            "pair.json",
            "--resume",
        ]
    )
    cases = [source_case(), source_case().model_copy(update={"case_id": "eval_job_002"})]
    selected = evaluate_agent.select_cases(cases, arguments.case_id)
    assert [case.case_id for case in selected] == arguments.case_id
    assert arguments.output == Path("pair.json")
    assert arguments.resume
    with pytest.raises(SystemExit):
        evaluate_agent.parse_arguments([])
    with pytest.raises(ValueError, match="Unknown"):
        evaluate_agent.select_cases(cases, ["missing"])
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_agent.select_cases(cases, ["eval_job_001", "eval_job_001"])


def test_snapshot_hash_changes_with_vectors_and_does_not_store_them() -> None:
    session = MagicMock()
    factory = MagicMock()
    factory.return_value.__enter__.return_value = session
    session.execute.return_value.all.return_value = [("private-evidence", [1.0, 0.0])]
    first = evaluate_agent.retrieval_snapshot_hash(factory, "profile", "model")
    assert first == stable_hash([("private-evidence", [1.0, 0.0])])
    session.execute.return_value.all.return_value = [("private-evidence", [0.0, 1.0])]
    assert evaluate_agent.retrieval_snapshot_hash(factory, "profile", "model") != first
    statement = session.execute.call_args.args[0]
    assert "ORDER BY evidence_items.evidence_id" in str(statement)
    assert "model_name" in str(statement)


def test_cli_uses_read_only_snapshot_and_current_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(profile().model_dump_json(), encoding="utf-8")
    settings = Settings(database_url="postgresql://unused", candidate_profile_path=profile_path)
    monkeypatch.setattr(evaluate_agent, "Settings", lambda: settings)
    monkeypatch.setattr(evaluate_agent, "configure_logging", lambda **kwargs: None)
    case = source_case().model_copy(update={"raw_job_text": "CURRENT"})
    monkeypatch.setattr(evaluate_agent, "load_system_evaluation_cases", lambda directory: [case])
    engine = MagicMock()
    connection = MagicMock()
    engine.connect.return_value.execution_options.return_value.__enter__.return_value = connection
    monkeypatch.setattr(evaluate_agent, "create_db_engine", lambda url: engine)
    sessions = MagicMock()
    monkeypatch.setattr(evaluate_agent, "sessionmaker", sessions)
    monkeypatch.setattr(evaluate_agent, "retrieval_snapshot_hash", lambda *args: "snapshot")
    monkeypatch.setattr(evaluate_agent, "evaluation_code_hash", lambda root: "code")
    builds: list[object] = []
    monkeypatch.setattr(
        evaluate_agent, "build_evaluation_runtime", lambda *args: builds.append(args)
    )

    def paired(
        cases: Any, candidate: Any, metadata: Any, factory: Any, output: Any, **kwargs: Any
    ) -> Any:
        assert cases == [case]
        assert candidate == profile()
        assert metadata.retrieval_snapshot_hash == "snapshot"
        assert metadata.job_text_hashes[case.case_id] == stable_hash("CURRENT")
        factory()
        return PairedEvaluationRun(
            metadata=metadata,
            fingerprint=stable_hash(metadata.model_dump(mode="json")),
            cases=[PairedCaseResult(case_id=case.case_id)],
        )

    monkeypatch.setattr(evaluate_agent, "evaluate_paired_agent", paired)
    assert (
        evaluate_agent.main(["--case-id", case.case_id, "--output", str(tmp_path / "out.json")])
        == 0
    )
    engine.connect.return_value.execution_options.assert_called_once_with(
        isolation_level="REPEATABLE READ"
    )
    connection.exec_driver_sql.assert_called_once_with("SET TRANSACTION READ ONLY")
    assert sessions.call_args.kwargs["bind"] is connection
    assert sessions.call_args.kwargs["join_transaction_mode"] == "create_savepoint"
    assert cast(tuple[object, ...], builds[0])[1] is sessions.return_value
    engine.dispose.assert_called_once()


def test_cli_errors_do_not_print_secrets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failure() -> Settings:
        raise RuntimeError("PRIVATE PASSWORD")

    monkeypatch.setattr(evaluate_agent, "Settings", failure)
    assert evaluate_agent.main(["--case-id", "eval_job_001"]) == 1
    assert capsys.readouterr().err == "Agent evaluation aborted: RuntimeError\n"
