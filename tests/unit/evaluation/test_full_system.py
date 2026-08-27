from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from application_agent.domain.enums import (
    Recommendation,
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import (
    CandidateProfile,
    FitScore,
    JobAdvertisement,
    JobFitReport,
    JobRequirement,
    RequirementMatch,
    RolePreferences,
)
from application_agent.evaluation import (
    CountingEmbeddingProvider,
    CountingLLMProvider,
    FullSystemEvaluationCase,
    FullSystemEvaluationCheckpoint,
    FullSystemEvaluationDataset,
    SystemEvaluationCase,
    build_full_system_labeling_template,
    evaluate_full_system,
    load_full_system_checkpoint,
    save_full_system_checkpoint,
)


def source_case() -> SystemEvaluationCase:
    return SystemEvaluationCase.model_validate(
        {
            "schema_version": "1.1",
            "case_id": "eval_job_001",
            "fit_bucket": "GOOD",
            "language": "en",
            "expected_title": "Engineer",
            "source_name": "fixture",
            "raw_job_text": "Python experience",
            "ground_truth": {
                "expected_requirements": [
                    {
                        "label_id": "gt_req_001",
                        "description": "Python experience",
                        "normalized_name": "python",
                        "source_text": "Python experience",
                        "category": "TECHNOLOGY",
                        "obligation": "MUST",
                        "retrieval_relevant_evidence_ids": ["ev-python"],
                        "match_supporting_evidence_ids": ["ev-python"],
                        "expected_match_status": "VERIFIED",
                        "label_decision": "SCORE",
                    }
                ],
                "expected_recommendation": "APPLY",
                "expected_hard_blockers": [],
            },
        }
    )


def report(*, evidence_ids: list[str] | None = None) -> JobFitReport:
    requirement = JobRequirement(
        requirement_id="req-1",
        description="Python experience",
        normalized_name="python",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1,
        source_text="Python experience",
    )
    return JobFitReport(
        job=JobAdvertisement(
            job_id="eval_job_001",
            title="Engineer",
            company="Example",
            raw_text="Python experience",
            source="test",
            parsed_requirements=[requirement],
        ),
        matches=[
            RequirementMatch(
                requirement_id="req-1",
                status=VerificationStatus.VERIFIED,
                evidence_ids=evidence_ids or ["ev-python"],
                confidence=1,
                explanation="Supported",
            )
        ],
        fit_score=FitScore(
            total_score=100,
            technical_score=100,
            experience_score=0,
            responsibility_score=0,
            preference_score=0,
            constraint_score=0,
            calculation_details={"must_coverage": 100},
        ),
        recommendation=Recommendation.APPLY,
        positioning_strategy="Pending",
        metadata={"hard_blockers": []},
    )


class Analyzer:
    def __init__(self, output: JobFitReport | Exception) -> None:
        self.output = output

    def analyze(self, **kwargs: Any) -> JobFitReport:
        del kwargs
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


class CountingAnalyzer(Analyzer):
    def __init__(self, output: JobFitReport | Exception) -> None:
        super().__init__(output)
        self.calls = 0

    def analyze(self, **kwargs: Any) -> JobFitReport:
        self.calls += 1
        return super().analyze(**kwargs)


class Counter:
    def __init__(self, calls: int = 0) -> None:
        self.calls = calls


def labeled_dataset() -> FullSystemEvaluationDataset:
    return FullSystemEvaluationDataset(
        cases=[
            FullSystemEvaluationCase(
                case_id="eval_job_001",
                source_case_id="eval_job_001",
                job_text="Python experience",
                expected_recommendation=Recommendation.APPLY,
                expected_hard_blockers=[],
            )
        ]
    )


def two_case_dataset() -> FullSystemEvaluationDataset:
    first = labeled_dataset().cases[0]
    return FullSystemEvaluationDataset(
        cases=[first, first.model_copy(update={"case_id": "eval_job_002"})]
    )


def test_template_deliberately_does_not_copy_existing_system_labels() -> None:
    template = build_full_system_labeling_template([source_case()])

    assert template.cases[0].expected_recommendation is None
    assert template.cases[0].expected_hard_blockers is None
    with pytest.raises(ValueError, match="not manually labeled"):
        template.cases[0].require_labels()


def test_evaluates_successful_report_and_aggregates_metrics() -> None:
    run = evaluate_full_system(
        labeled_dataset(),
        [source_case()],
        Analyzer(report()),
        CandidateProfile(profile_id="p", summary="Engineer", role_preferences=RolePreferences()),
        [Counter()],
        timestamp=datetime(2026, 8, 27, tzinfo=UTC),
    )

    result = run.cases[0]
    assert result.recommendation_correct is True
    assert result.hard_blocker_result.exact_match is True
    assert result.unsupported_claims == []
    assert result.schema_valid is True
    assert run.aggregate.recommendation_accuracy == 1
    assert run.aggregate.hard_blocker_f1 == 1
    assert run.aggregate.unsupported_claim_rate == 0
    assert run.aggregate.schema_validation_rate == 1


def test_flags_positive_claim_using_evidence_outside_manual_support() -> None:
    run = evaluate_full_system(
        labeled_dataset(),
        [source_case()],
        Analyzer(report(evidence_ids=["ev-other"])),
        CandidateProfile(profile_id="p", summary="Engineer", role_preferences=RolePreferences()),
        [Counter()],
    )

    assert len(run.cases[0].unsupported_claims) == 1
    assert run.aggregate.unsupported_claim_rate == 1


def test_preserves_per_case_result_when_analysis_fails() -> None:
    run = evaluate_full_system(
        labeled_dataset(),
        [source_case()],
        Analyzer(RuntimeError("model unavailable")),
        CandidateProfile(profile_id="p", summary="Engineer", role_preferences=RolePreferences()),
        [Counter()],
    )

    assert run.cases[0].error is not None
    assert run.cases[0].error.error_type == "RuntimeError"
    assert run.cases[0].schema_valid is False
    assert run.aggregate.schema_validation_rate == 0


class FakeLLM:
    def generate_structured(self, **kwargs: Any) -> Any:
        return kwargs["output_schema"]()


class EmptyOutput(BaseModel):
    pass


class FakeEmbedding:
    def embed(self, text: str) -> list[float]:
        return [float(len(text))]


def test_counting_providers_count_logical_invocations() -> None:
    llm = CountingLLMProvider(FakeLLM())
    embedding = CountingEmbeddingProvider(FakeEmbedding())

    llm.generate_structured(system_prompt="s", user_prompt="u", output_schema=EmptyOutput)
    embedding.embed("text")

    assert llm.calls == 1
    assert embedding.calls == 1


def test_writes_checkpoint_after_each_completed_case(tmp_path: Path) -> None:
    dataset = two_case_dataset()
    checkpoint_path = tmp_path / "checkpoint.json"
    observed_case_counts: list[int] = []

    def save_and_observe(results: list[Any]) -> None:
        save_full_system_checkpoint(dataset, results, checkpoint_path)
        checkpoint = FullSystemEvaluationCheckpoint.model_validate_json(
            checkpoint_path.read_text(encoding="utf-8")
        )
        observed_case_counts.append(len(checkpoint.cases))

    evaluate_full_system(
        dataset,
        [source_case()],
        Analyzer(report()),
        CandidateProfile(profile_id="p", summary="Engineer", role_preferences=RolePreferences()),
        [Counter()],
        on_case_completed=save_and_observe,
    )

    assert observed_case_counts == [1, 2]
    assert not (tmp_path / ".checkpoint.json.tmp").exists()


def test_resume_skips_completed_cases() -> None:
    dataset = two_case_dataset()
    initial = (
        evaluate_full_system(
            labeled_dataset(),
            [source_case()],
            Analyzer(report()),
            CandidateProfile(
                profile_id="p", summary="Engineer", role_preferences=RolePreferences()
            ),
            [Counter()],
        )
        .cases[0]
        .model_copy(update={"runtime_seconds": 12.5, "model_calls": 7})
    )
    analyzer = CountingAnalyzer(report(evidence_ids=["ev-other"]))

    resumed = evaluate_full_system(
        dataset,
        [source_case()],
        analyzer,
        CandidateProfile(profile_id="p", summary="Engineer", role_preferences=RolePreferences()),
        [Counter()],
        completed_results=[initial],
    )

    assert analyzer.calls == 1
    assert resumed.cases[0] == initial


def test_aggregation_after_resume_uses_preserved_results() -> None:
    dataset = two_case_dataset()
    initial = (
        evaluate_full_system(
            labeled_dataset(),
            [source_case()],
            Analyzer(report()),
            CandidateProfile(
                profile_id="p", summary="Engineer", role_preferences=RolePreferences()
            ),
            [Counter()],
        )
        .cases[0]
        .model_copy(update={"runtime_seconds": 12.5, "model_calls": 7})
    )

    resumed = evaluate_full_system(
        dataset,
        [source_case()],
        Analyzer(report(evidence_ids=["ev-other"])),
        CandidateProfile(profile_id="p", summary="Engineer", role_preferences=RolePreferences()),
        [Counter()],
        completed_results=[initial],
    )

    assert resumed.aggregate.number_of_cases == 2
    assert resumed.aggregate.total_model_calls == 7
    assert resumed.aggregate.total_runtime_seconds >= 12.5
    assert resumed.aggregate.unsupported_claim_rate == 0.5


def test_rejects_checkpoint_for_different_label_dataset(tmp_path: Path) -> None:
    dataset = labeled_dataset()
    checkpoint_path = tmp_path / "checkpoint.json"
    save_full_system_checkpoint(dataset, [], checkpoint_path)
    changed_dataset = dataset.model_copy(deep=True)
    changed_dataset.cases[0].human_note = "Label was reviewed again"

    with pytest.raises(ValueError, match="incompatible with the current label dataset"):
        load_full_system_checkpoint(changed_dataset, checkpoint_path)
