"""Small paired runner with workflow-level checkpoints and payload-free results."""

import hashlib
import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from application_agent.adapters.retrieval.hybrid import (
    FUSION_CANDIDATE_LIMIT,
    RRF_K,
    RRF_SCORE_SCALE,
)
from application_agent.config import Settings
from application_agent.domain.enums import AgentPhase
from application_agent.domain.models import CandidateProfile, JobFitReport
from application_agent.domain.models.types import NonEmptyStr
from application_agent.evaluation.agent import (
    AgentEvaluationResult,
    AgentVsWorkflowComparison,
    WorkflowEvaluationResult,
    compare_agent_vs_workflow,
    extract_agent_evaluation_result,
)
from application_agent.evaluation.agent_runtime import EvaluationRuntime
from application_agent.evaluation.models import SystemEvaluationCase
from application_agent.evidence_matcher import MAX_EVIDENCE_CANDIDATES


def stable_hash(value: object) -> str:
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class EvaluationMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["agent-paired-1.0"] = "agent-paired-1.0"
    case_ids: list[NonEmptyStr]
    job_text_hashes: dict[str, str]
    profile_hash: str
    model_settings: dict[str, str | int | float]
    retrieval_settings: dict[str, str | int]
    retrieval_snapshot_hash: str
    code_hash: str
    persistence_mode: Literal["evaluation/in-memory"] = "evaluation/in-memory"
    execution_order: Literal["deterministic_then_agent"] = "deterministic_then_agent"
    runtime_definition: str = (
        "Wall-clock workflow call, excluding construction and checkpoint I/O; agent includes "
        "profile loading and the real SaveAnalysisUseCase with in-memory repositories."
    )


def build_evaluation_metadata(
    cases: Sequence[SystemEvaluationCase],
    profile: CandidateProfile,
    settings: Settings,
    *,
    retrieval_snapshot_hash: str,
    code_hash: str,
) -> EvaluationMetadata:
    ids = [case.case_id for case in cases]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Evaluation requires a nonempty, unique case selection")
    return EvaluationMetadata(
        case_ids=ids,
        job_text_hashes={case.case_id: stable_hash(case.raw_job_text) for case in cases},
        profile_hash=stable_hash(profile.model_dump(mode="json")),
        model_settings={
            "provider": settings.llm_provider,
            "generation_model": settings.ollama_model,
            "embedding_model": settings.ollama_embedding_model,
            "temperature": settings.ollama_temperature,
            "num_predict": settings.ollama_num_predict,
            "num_ctx": settings.ollama_num_ctx,
            "parser_batch_size": settings.requirement_parser_batch_size,
            "connect_timeout": settings.ollama_connect_timeout,
            "read_timeout": settings.ollama_read_timeout,
            "max_retries": settings.ollama_max_retries,
            "endpoint_hash": stable_hash(settings.ollama_base_url),
        },
        retrieval_settings={
            "retriever": "hybrid/keyword/pgvector-exact",
            "deterministic_top_k": 5,
            "agent_top_k": 10,
            "matcher_max_candidates": MAX_EVIDENCE_CANDIDATES,
            "fusion_candidate_limit": FUSION_CANDIDATE_LIMIT,
            "rrf_k": RRF_K,
            "rrf_score_scale": RRF_SCORE_SCALE,
            "snapshot_mode": "postgresql-repeatable-read/read-only",
        },
        retrieval_snapshot_hash=retrieval_snapshot_hash,
        code_hash=code_hash,
    )


class AgentWorkflowAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workflow: WorkflowEvaluationResult
    # An unexpected exception escaping run() provides no trustworthy final state.
    # Preserve its failed attempt, rather than inventing zero tool counts/terminal state.
    metrics: AgentEvaluationResult | None
    planner_llm_calls: int = Field(ge=0)
    analysis_llm_calls: int = Field(ge=0)

    @model_validator(mode="after")
    def consistent_usage(self) -> "AgentWorkflowAttempt":
        if self.workflow.workflow_type != "agent":
            raise ValueError("Agent attempt must contain agent workflow result")
        if self.workflow.logical_llm_calls != self.planner_llm_calls + self.analysis_llm_calls:
            raise ValueError("Agent logical LLM counts must sum to total")
        if self.metrics is None and (self.workflow.success or self.workflow.error_class is None):
            raise ValueError("Missing agent state requires a failed attempt with an error class")
        return self


class PairedCaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: NonEmptyStr
    deterministic_status: Literal["pending", "completed"] = "pending"
    agent_status: Literal["pending", "completed"] = "pending"
    comparison_status: Literal["pending", "completed"] = "pending"
    deterministic: WorkflowEvaluationResult | None = None
    agent: AgentWorkflowAttempt | None = None
    comparison: AgentVsWorkflowComparison | None = None

    @model_validator(mode="after")
    def consistent_progress(self) -> "PairedCaseResult":
        for status, result in [
            (self.deterministic_status, self.deterministic),
            (self.agent_status, self.agent),
            (self.comparison_status, self.comparison),
        ]:
            if (status == "completed") != (result is not None):
                raise ValueError("Checkpoint status does not match stored result")
        if self.deterministic is not None and self.deterministic.workflow_type != "deterministic":
            raise ValueError("Deterministic slot must contain deterministic result")
        if (
            self.agent is not None
            and self.agent.metrics is not None
            and self.agent.metrics.case_id != self.case_id
        ):
            raise ValueError("Agent metric case ID differs")
        if self.comparison is not None:
            if self.deterministic is None or self.agent is None:
                raise ValueError("Comparison requires both completed attempts")
            expected = compare_agent_vs_workflow(
                self.case_id, self.deterministic, self.agent.workflow
            )
            if self.comparison != expected:
                raise ValueError("Stored comparison differs from workflow results")
        return self


class PairedEvaluationRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fingerprint: str
    metadata: EvaluationMetadata
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    cases: list[PairedCaseResult]

    @model_validator(mode="after")
    def consistent_selection(self) -> "PairedEvaluationRun":
        ids = [case.case_id for case in self.cases]
        if not ids or len(ids) != len(set(ids)) or ids != self.metadata.case_ids:
            raise ValueError("Checkpoint cases do not match the ordered selection")
        if self.fingerprint != stable_hash(self.metadata.model_dump(mode="json")):
            raise ValueError("Checkpoint metadata fingerprint differs")
        return self


def save_paired_checkpoint(run: PairedEvaluationRun, path: Path) -> None:
    """Same atomic sibling-temp-file/replace pattern as Phase 17; also the final JSON."""
    validated = PairedEvaluationRun.model_validate(run.model_dump(mode="python"))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(validated.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_paired_checkpoint(path: Path, metadata: EvaluationMetadata) -> PairedEvaluationRun:
    run = PairedEvaluationRun.model_validate_json(path.read_text(encoding="utf-8"))
    if run.fingerprint != stable_hash(metadata.model_dump(mode="json")):
        raise ValueError("Checkpoint is incompatible with current evaluation inputs/settings")
    return run


def _deterministic_attempt(
    runtime: EvaluationRuntime, case: SystemEvaluationCase, profile: CandidateProfile
) -> WorkflowEvaluationResult:
    calls_before = runtime.analysis_llm.calls
    embeddings_before = runtime.embedding.calls
    started = perf_counter()
    report: JobFitReport | None = None
    error_class = None
    try:
        output = runtime.analyzer.analyze(
            job_text=case.raw_job_text,
            profile=profile.model_copy(deep=True),
            job_id=case.case_id,
            source=f"agent-evaluation:{case.case_id}",
        )
        duration = perf_counter() - started
        report = JobFitReport.model_validate_json(output.model_dump_json())
    except Exception as error:
        duration = perf_counter() - started
        error_class = type(error).__name__
    return WorkflowEvaluationResult(
        workflow_type="deterministic",
        success=report is not None,
        report_valid=report is not None,
        score=report.fit_score.total_score if report is not None else None,
        recommendation=report.recommendation if report is not None else None,
        runtime_seconds=duration,
        logical_llm_calls=runtime.analysis_llm.calls - calls_before,
        embedding_calls=runtime.embedding.calls - embeddings_before,
        error_class=error_class,
    )


def _agent_attempt(
    runtime: EvaluationRuntime, case: SystemEvaluationCase, profile: CandidateProfile
) -> AgentWorkflowAttempt:
    analysis_before, planner_before = runtime.analysis_llm.calls, runtime.planner_llm.calls
    embeddings_before = runtime.embedding.calls
    started = perf_counter()
    metrics = None
    report: JobFitReport | None = None
    error_class = None
    try:
        result = runtime.orchestrator.run(
            job_id=case.case_id, profile_id=profile.profile_id, job_text=case.raw_job_text
        )
        duration = perf_counter() - started
        metrics = extract_agent_evaluation_result(
            case.case_id,
            result,
            runtime_seconds=duration,
            observation=runtime.observation,
            logical_llm_calls=(
                runtime.analysis_llm.calls
                - analysis_before
                + runtime.planner_llm.calls
                - planner_before
            ),
            embedding_calls=runtime.embedding.calls - embeddings_before,
        )
        if result.state.final_report is not None:
            report = JobFitReport.model_validate_json(result.state.final_report.model_dump_json())
        # run() deliberately returns FAILED rather than exposing the underlying exception.
        if result.state.phase is AgentPhase.FAILED:
            error_class = "AgentRunFailed"
    except Exception as error:
        duration = perf_counter() - started
        error_class = type(error).__name__
    analysis_calls = runtime.analysis_llm.calls - analysis_before
    planner_calls = runtime.planner_llm.calls - planner_before
    return AgentWorkflowAttempt(
        workflow=WorkflowEvaluationResult(
            workflow_type="agent",
            success=metrics is not None and metrics.success and report is not None,
            report_valid=report is not None,
            score=report.fit_score.total_score if report is not None else None,
            recommendation=report.recommendation if report is not None else None,
            runtime_seconds=duration,
            logical_llm_calls=analysis_calls + planner_calls,
            embedding_calls=runtime.embedding.calls - embeddings_before,
            error_class=error_class,
        ),
        metrics=metrics,
        planner_llm_calls=planner_calls,
        analysis_llm_calls=analysis_calls,
    )


def evaluate_paired_agent(
    cases: Sequence[SystemEvaluationCase],
    profile: CandidateProfile,
    metadata: EvaluationMetadata,
    runtime_factory: Callable[[], EvaluationRuntime],
    output: Path,
    *,
    resume: bool = False,
) -> PairedEvaluationRun:
    """Checkpoint every completed attempt, including failures; never resume an agent state.

    runtime_factory must return fresh run-local observation and repositories. Construction
    errors abort before an attempt starts; workflow exceptions become completed results.
    KeyboardInterrupt/SystemExit propagate, preserving the previous durable checkpoint.
    """
    if (
        [case.case_id for case in cases] != metadata.case_ids
        or {case.case_id: stable_hash(case.raw_job_text) for case in cases}
        != metadata.job_text_hashes
        or stable_hash(profile.model_dump(mode="json")) != metadata.profile_hash
    ):
        raise ValueError("Runtime inputs differ from fingerprint metadata")
    if resume:
        run = load_paired_checkpoint(output, metadata)
    else:
        if output.exists():
            raise FileExistsError(
                "Evaluation output already exists; use --resume or another --output"
            )
        run = PairedEvaluationRun(
            fingerprint=stable_hash(metadata.model_dump(mode="json")),
            metadata=metadata,
            cases=[PairedCaseResult(case_id=case.case_id) for case in cases],
        )
        save_paired_checkpoint(run, output)
    for case, paired in zip(cases, run.cases, strict=True):
        if paired.deterministic_status == "pending":
            paired.deterministic = _deterministic_attempt(runtime_factory(), case, profile)
            paired.deterministic_status = "completed"
            save_paired_checkpoint(run, output)
        if paired.agent_status == "pending":
            paired.agent = _agent_attempt(runtime_factory(), case, profile)
            paired.agent_status = "completed"
            save_paired_checkpoint(run, output)
        if paired.comparison_status == "pending":
            assert paired.deterministic is not None and paired.agent is not None
            paired.comparison = compare_agent_vs_workflow(
                case.case_id, paired.deterministic, paired.agent.workflow
            )
            paired.comparison_status = "completed"
            save_paired_checkpoint(run, output)
    return run
