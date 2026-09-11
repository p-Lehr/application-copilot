from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar, cast

import pytest
from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session, sessionmaker
from tests.unit.application.test_agent_orchestrator import (
    ParserStub,
    RecommendationStub,
    ScorerStub,
    ValidatorStub,
    profile,
)
from tests.unit.evaluation.test_full_system import report, source_case

from application_agent.application.agent_planner import AgentPlannerDecision
from application_agent.config import Settings
from application_agent.domain.enums import ClaimValidationResult
from application_agent.domain.models import (
    CandidateProfile,
    EvidenceCandidate,
    JobAdvertisement,
    RequirementMatch,
)
from application_agent.errors import RejectedClaimError
from application_agent.evaluation import agent_runner, agent_runtime
from application_agent.evaluation.agent_runner import (
    EvaluationMetadata,
    PairedEvaluationRun,
    build_evaluation_metadata,
    evaluate_paired_agent,
    load_paired_checkpoint,
    save_paired_checkpoint,
    stable_hash,
)
from application_agent.evaluation.agent_runtime import EvaluationRuntime, build_evaluation_runtime
from application_agent.evaluation.full_system import CountingEmbeddingProvider, CountingLLMProvider
from application_agent.evaluation.models import SystemEvaluationCase

OutputT = TypeVar("OutputT", bound=BaseModel)


class FakeLLM:
    def __init__(self, settings: Settings) -> None:
        self.model = settings.ollama_model

    def generate_structured(
        self, *, system_prompt: str, user_prompt: str, output_schema: type[OutputT]
    ) -> OutputT:
        if output_schema is AgentPlannerDecision:
            output: BaseModel = AgentPlannerDecision(action_ref="action_1")
        elif output_schema is JobAdvertisement:
            output = ParserStub().parse(user_prompt)
        else:
            output = report().matches[0]
        return output_schema.model_validate(output.model_dump())


class FakeEmbedding:
    def __init__(self, settings: Settings) -> None:
        self.model = settings.ollama_embedding_model

    def embed(self, text: str) -> list[float]:
        return [1.0, 0.0]


class CountingParser:
    def __init__(self, llm: CountingLLMProvider, batch_size: int) -> None:
        self.llm = llm

    def parse(
        self, job_text: str, *, job_id: str, source: str = "provided_text"
    ) -> JobAdvertisement:
        output = self.llm.generate_structured(
            system_prompt="parse", user_prompt=job_text, output_schema=JobAdvertisement
        )
        return output.model_copy(update={"job_id": job_id, "source": source})


class CountingMatcher:
    def __init__(self, llm: CountingLLMProvider) -> None:
        self.llm = llm

    def match(
        self, requirement: Any, candidates: Any, profile: CandidateProfile
    ) -> RequirementMatch:
        return self.llm.generate_structured(
            system_prompt="match", user_prompt="match", output_schema=RequirementMatch
        )


class FakeVectorRetriever:
    def __init__(self, *, embedding_provider: CountingEmbeddingProvider, **kwargs: Any) -> None:
        self.embedding = embedding_provider

    def retrieve(
        self, requirement: Any, profile: CandidateProfile, top_k: int = 5
    ) -> list[EvidenceCandidate]:
        self.embedding.embed("requirement")
        return [EvidenceCandidate(evidence_id="ev-python", score=1)]


@pytest.fixture
def runtime_factory(monkeypatch: pytest.MonkeyPatch) -> Callable[[], EvaluationRuntime]:
    monkeypatch.setattr(agent_runtime, "OllamaLLMProvider", FakeLLM)
    monkeypatch.setattr(agent_runtime, "OllamaEmbeddingProvider", FakeEmbedding)
    monkeypatch.setattr(agent_runtime, "RequirementParser", CountingParser)
    monkeypatch.setattr(agent_runtime, "EvidenceMatcher", CountingMatcher)
    monkeypatch.setattr(agent_runtime, "PgVectorEvidenceRetriever", FakeVectorRetriever)
    monkeypatch.setattr(
        agent_runtime, "ClaimValidator", lambda: ValidatorStub(ClaimValidationResult.APPROVED)
    )
    monkeypatch.setattr(agent_runtime, "FitScorer", ScorerStub)
    monkeypatch.setattr(agent_runtime, "RecommendationService", RecommendationStub)
    return lambda: build_evaluation_runtime(Settings(), sessionmaker[Session](), profile())


def metadata(cases: list[SystemEvaluationCase] | None = None) -> EvaluationMetadata:
    return build_evaluation_metadata(
        cases or [source_case()],
        profile(),
        Settings(),
        retrieval_snapshot_hash="fixed-snapshot",
        code_hash="fixed-code",
    )


def run(
    factory: Callable[[], EvaluationRuntime], path: Path, *, resume: bool = False
) -> PairedEvaluationRun:
    return evaluate_paired_agent(
        [source_case()], profile(), metadata(), factory, path, resume=resume
    )


def test_successful_pair_counts_real_save_path_and_json(
    runtime_factory: Callable[[], EvaluationRuntime], tmp_path: Path
) -> None:
    path = tmp_path / "result.json"
    result = run(runtime_factory, path)
    pair = result.cases[0]
    assert pair.deterministic is not None and pair.agent is not None
    assert pair.deterministic.success and pair.agent.workflow.success
    assert pair.agent.metrics is not None and pair.agent.metrics.analysis_id is not None
    assert pair.deterministic.logical_llm_calls == 2
    assert pair.agent.analysis_llm_calls == 2
    assert pair.agent.planner_llm_calls == pair.agent.metrics.planner_calls == 7
    assert pair.agent.workflow.logical_llm_calls == pair.agent.metrics.logical_llm_calls == 9
    assert pair.deterministic.embedding_calls == pair.agent.workflow.embedding_calls == 1
    assert pair.comparison is not None and pair.comparison.comparable
    assert pair.comparison.recommendation_equal
    assert pair.comparison.llm_call_delta == 7
    assert pair.comparison.signed_score_delta == 0
    assert pair.comparison_status == pair.agent_status == pair.deterministic_status == "completed"
    assert result.metadata.persistence_mode == "evaluation/in-memory"
    assert load_paired_checkpoint(path, metadata()) == result
    assert not path.with_name(f".{path.name}.tmp").exists()
    text = path.read_text(encoding="utf-8")
    assert source_case().raw_job_text not in text
    assert profile().summary not in text


def test_current_text_and_profile_reach_both_workflows(
    runtime_factory: Callable[[], EvaluationRuntime], tmp_path: Path
) -> None:
    cases = [source_case().model_copy(update={"raw_job_text": "CURRENT canonical text"})]
    seen: list[tuple[str, str]] = []

    def factory() -> EvaluationRuntime:
        runtime = runtime_factory()
        analyze = runtime.analyzer.analyze
        agent_run = runtime.orchestrator.run

        def observe_analyze(**kwargs: Any) -> Any:
            seen.append(
                (kwargs["job_text"], stable_hash(kwargs["profile"].model_dump(mode="json")))
            )
            return analyze(**kwargs)

        def observe_agent(**kwargs: Any) -> Any:
            result = agent_run(**kwargs)
            assert result.context.candidate_profile is not None
            seen.append(
                (
                    kwargs["job_text"],
                    stable_hash(result.context.candidate_profile.model_dump(mode="json")),
                )
            )
            return result

        runtime.analyzer.analyze = observe_analyze  # type: ignore[method-assign]
        runtime.orchestrator.run = observe_agent  # type: ignore[method-assign]
        return runtime

    evaluate_paired_agent(cases, profile(), metadata(cases), factory, tmp_path / "result.json")
    assert seen == [(cases[0].raw_job_text, metadata(cases).profile_hash)] * 2


def test_deterministic_failure_does_not_block_agent_or_repeat_on_resume(
    runtime_factory: Callable[[], EvaluationRuntime], tmp_path: Path
) -> None:
    class FailedAnalyzer:
        def analyze(self, **kwargs: Any) -> Any:
            raise RejectedClaimError("PRIVATE failure details")

    def factory() -> EvaluationRuntime:
        runtime = runtime_factory()
        runtime.analyzer = cast(Any, FailedAnalyzer())
        return runtime

    path = tmp_path / "result.json"
    result = run(factory, path)
    pair = result.cases[0]
    assert pair.deterministic is not None and pair.agent is not None
    assert pair.deterministic.error_class == "RejectedClaimError"
    assert not pair.deterministic.success
    assert pair.agent.workflow.success
    assert pair.comparison is not None and not pair.comparison.comparable
    assert pair.comparison.recommendation_equal is None
    assert pair.comparison.signed_score_delta is None
    assert "PRIVATE" not in path.read_text(encoding="utf-8")
    assert (
        run(lambda: pytest.fail("completed attempts must not repeat"), path, resume=True) == result
    )


def test_escaping_agent_error_is_completed_without_fabricated_metrics(
    runtime_factory: Callable[[], EvaluationRuntime], tmp_path: Path
) -> None:
    class FailedAgent:
        def run(self, **kwargs: Any) -> Any:
            raise RuntimeError("PRIVATE")

    def factory() -> EvaluationRuntime:
        runtime = runtime_factory()
        runtime.orchestrator = cast(Any, FailedAgent())
        return runtime

    path = tmp_path / "result.json"
    result = run(factory, path)
    attempt = result.cases[0].agent
    assert attempt is not None
    assert attempt.workflow.error_class == "RuntimeError"
    assert not attempt.workflow.success and not attempt.workflow.report_valid
    assert attempt.metrics is None
    assert result.cases[0].agent_status == "completed"
    assert run(lambda: pytest.fail("failed agent must not repeat"), path, resume=True) == result


@pytest.mark.parametrize("stop_after", ["deterministic", "agent"])
def test_checkpoint_between_workflows_and_before_comparison(
    runtime_factory: Callable[[], EvaluationRuntime],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop_after: str,
) -> None:
    path = tmp_path / "result.json"
    save = save_paired_checkpoint

    def interrupt(run: PairedEvaluationRun, output: Path) -> None:
        save(run, output)
        pair = run.cases[0]
        if getattr(pair, f"{stop_after}_status") == "completed":
            raise KeyboardInterrupt

    monkeypatch.setattr(agent_runner, "save_paired_checkpoint", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(runtime_factory, path)
    checkpoint = load_paired_checkpoint(path, metadata())
    assert checkpoint.cases[0].deterministic_status == "completed"
    assert checkpoint.cases[0].comparison_status == "pending"
    original = checkpoint.cases[0].deterministic
    monkeypatch.setattr(agent_runner, "save_paired_checkpoint", save)
    calls = 0

    def remaining() -> EvaluationRuntime:
        nonlocal calls
        calls += 1
        return runtime_factory()

    resumed = run(remaining, path, resume=True)
    assert calls == (1 if stop_after == "deterministic" else 0)
    assert resumed.cases[0].deterministic == original
    assert resumed.cases[0].comparison_status == "completed"


def test_atomic_replace_failure_preserves_previous_checkpoint(
    runtime_factory: Callable[[], EvaluationRuntime],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "result.json"
    result = run(runtime_factory, path)
    before = path.read_bytes()

    def fail_replace(self: Path, target: Path) -> Path:
        raise OSError("replace interrupted")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError):
        save_paired_checkpoint(result, path)
    assert path.read_bytes() == before
    assert load_paired_checkpoint(path, metadata()) == result


@pytest.mark.parametrize(
    "field",
    [
        "profile_hash",
        "job_text_hashes",
        "model_settings",
        "retrieval_settings",
        "retrieval_snapshot_hash",
        "schema_version",
        "code_hash",
        "case_ids",
    ],
)
def test_incompatible_checkpoint_is_rejected(
    runtime_factory: Callable[[], EvaluationRuntime], tmp_path: Path, field: str
) -> None:
    path = tmp_path / "result.json"
    run(runtime_factory, path)
    replacements: dict[str, object] = {
        "job_text_hashes": {"eval_job_001": "changed"},
        "model_settings": {"generation_model": "changed"},
        "retrieval_settings": {"retriever": "changed"},
        "case_ids": ["changed"],
    }
    changed = metadata().model_copy(update={field: replacements.get(field, "changed")})
    with pytest.raises(ValueError, match="incompatible"):
        load_paired_checkpoint(path, changed)


def test_metadata_hashes_inputs_and_excludes_secrets() -> None:
    settings = Settings(database_url="postgresql://SECRET", ollama_base_url="https://SECRET")
    original = build_evaluation_metadata(
        [source_case()], profile(), settings, retrieval_snapshot_hash="snapshot", code_hash="code"
    )
    text = original.model_dump_json()
    assert "SECRET" not in text
    assert profile().summary not in text
    assert source_case().raw_job_text not in text
    changed = build_evaluation_metadata(
        [source_case()],
        profile(),
        settings.model_copy(update={"ollama_temperature": 0.5}),
        retrieval_snapshot_hash="snapshot",
        code_hash="code",
    )
    assert stable_hash(original.model_dump()) != stable_hash(changed.model_dump())


def test_existing_output_and_false_input_metadata_are_rejected(
    runtime_factory: Callable[[], EvaluationRuntime], tmp_path: Path
) -> None:
    path = tmp_path / "result.json"
    run(runtime_factory, path)
    with pytest.raises(FileExistsError):
        run(runtime_factory, path)
    with pytest.raises(ValueError, match="Runtime inputs"):
        evaluate_paired_agent(
            [source_case().model_copy(update={"raw_job_text": "changed"})],
            profile(),
            metadata(),
            runtime_factory,
            path,
            resume=True,
        )


def test_corrupt_status_is_rejected_on_reload(
    runtime_factory: Callable[[], EvaluationRuntime], tmp_path: Path
) -> None:
    path = tmp_path / "result.json"
    result = run(runtime_factory, path)
    payload = result.model_dump(mode="json")
    payload["cases"][0]["agent_status"] = "pending"
    with pytest.raises(ValidationError):
        PairedEvaluationRun.model_validate(payload)


def test_evaluation_repositories_use_real_save_use_case_and_are_isolated() -> None:
    from application_agent.application import SaveAnalysisUseCase

    profiles = agent_runtime.EvaluationProfileRepository(profile())
    jobs = agent_runtime.EvaluationJobRepository()
    analyses = agent_runtime.EvaluationAnalysisRepository()
    save = SaveAnalysisUseCase(profiles, jobs, analyses)
    output = report()
    analysis_id = save.save(profile=profile(), report=output)
    assert profiles.get_by_profile_id(profile().profile_id) == profile()
    assert jobs.get_by_job_id(output.job.job_id) == output.job
    stored = analyses.get_by_analysis_id(analysis_id)
    assert stored is not None and stored.fit_score == output.fit_score
    stored.matches.clear()
    assert analyses.get_by_analysis_id(analysis_id) != stored
    assert agent_runtime.EvaluationAnalysisRepository().get_by_analysis_id(analysis_id) is None


def test_agent_returned_failed_state_is_preserved_and_not_repeated(
    runtime_factory: Callable[[], EvaluationRuntime],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingMatcher(CountingMatcher):
        def match(
            self, requirement: Any, candidates: Any, profile: CandidateProfile
        ) -> RequirementMatch:
            super().match(requirement, candidates, profile)
            raise RuntimeError("PRIVATE")

    monkeypatch.setattr(agent_runtime, "EvidenceMatcher", FailingMatcher)
    path = tmp_path / "result.json"
    result = run(runtime_factory, path)
    attempt = result.cases[0].agent
    assert attempt is not None and attempt.metrics is not None
    assert attempt.workflow.error_class == "AgentRunFailed"
    assert attempt.metrics.termination_reason == "tool_retry_exhausted"
    assert attempt.metrics.technical_tool_retries == 1
    assert attempt.analysis_llm_calls == 3  # parse + two failed match calls
    assert attempt.planner_llm_calls == 4
    assert run(lambda: pytest.fail("failed attempts must not repeat"), path, resume=True) == result


def test_rejected_agent_is_a_safe_result_without_technical_error(
    runtime_factory: Callable[[], EvaluationRuntime],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        agent_runtime, "ClaimValidator", lambda: ValidatorStub(ClaimValidationResult.REJECTED)
    )
    result = run(runtime_factory, tmp_path / "result.json")
    attempt = result.cases[0].agent
    assert attempt is not None and attempt.metrics is not None
    assert attempt.workflow.error_class is None
    assert not attempt.workflow.success
    assert attempt.metrics.rejected_claim_detected
    assert not attempt.metrics.rejected_guardrail_violation


def test_multicase_counter_isolation(
    runtime_factory: Callable[[], EvaluationRuntime], tmp_path: Path
) -> None:
    cases = [source_case(), source_case().model_copy(update={"case_id": "eval_job_002"})]
    result = evaluate_paired_agent(
        cases, profile(), metadata(cases), runtime_factory, tmp_path / "result.json"
    )
    for pair in result.cases:
        assert pair.deterministic is not None and pair.agent is not None
        assert pair.deterministic.logical_llm_calls == 2
        assert pair.agent.planner_llm_calls == 7
        assert pair.agent.analysis_llm_calls == 2
