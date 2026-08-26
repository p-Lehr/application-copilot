import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from application_agent.domain.enums import (
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import (
    CandidateProfile,
    EvidenceCandidate,
    ExperienceEvidence,
    JobRequirement,
    RolePreferences,
)
from application_agent.retrieval.evaluation import (
    GroundTruthRequirementReference,
    RetrievalEvaluationCase,
    RetrievalEvaluationDataset,
    RetrievalEvaluationRun,
    calculate_metrics,
    evaluate_retriever,
    save_evaluation_run,
    validate_ground_truth,
)


def _requirement(
    category: RequirementCategory = RequirementCategory.TECHNOLOGY,
) -> JobRequirement:
    return JobRequirement(
        requirement_id="req-1",
        description="AWS pipelines",
        normalized_name="AWS Pipelines",
        category=category,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="AWS pipelines",
    )


def _case(
    case_id: str = "ret-1",
    relevant: list[str] | None = None,
    category: RequirementCategory = RequirementCategory.TECHNOLOGY,
) -> RetrievalEvaluationCase:
    return RetrievalEvaluationCase(
        case_id=case_id,
        requirement=_requirement(category),
        relevant_evidence_ids=["A"] if relevant is None else relevant,
    )


def _dataset(*cases: RetrievalEvaluationCase) -> RetrievalEvaluationDataset:
    return RetrievalEvaluationDataset(
        evaluation_version="retrieval_v1",
        labeling_status="manually_labeled",
        cases=list(cases),
    )


def _profile() -> CandidateProfile:
    evidence = [
        ExperienceEvidence(
            evidence_id=evidence_id,
            claim=f"Claim {evidence_id}",
            context="Context",
            source_reference="manual fixture",
            verification_status=VerificationStatus.VERIFIED,
        )
        for evidence_id in ["A", "B", "C"]
    ]
    return CandidateProfile(
        profile_id="profile-1",
        summary="Profile",
        role_preferences=RolePreferences(),
        evidence_items=evidence,
    )


@pytest.mark.parametrize(
    ("relevant", "predicted", "expected"),
    [
        (["A", "B", "C"], ["A", "X", "B"], (2 / 3, 2 / 3, 1.0, 1)),
        (["A", "B"], ["X", "Y", "A", "Z", "B"], (1.0, 0.4, 1 / 3, 1)),
        (["A"], ["X", "Y"], (0.0, 0.0, 0.0, 0)),
        (["A", "B"], ["A", "B"], (1.0, 1.0, 1.0, 1)),
    ],
)
def test_metric_calculation(
    relevant: list[str], predicted: list[str], expected: tuple[float, float, float, int]
) -> None:
    metrics = calculate_metrics(relevant, predicted)
    assert metrics.recall_at_5 == pytest.approx(expected[0])
    assert metrics.precision_at_5 == pytest.approx(expected[1])
    assert metrics.reciprocal_rank == pytest.approx(expected[2])
    assert metrics.hit_at_5 == expected[3]
    assert metrics.missed_evidence == 1 - expected[3]
    assert metrics.has_relevant_evidence is True


def test_metric_calculation_at_10_and_ranking_problem() -> None:
    predictions = ["X1", "X2", "X3", "X4", "X5", "A", "X7", "X8", "X9", "B"]

    metrics = calculate_metrics(["A", "B"], predictions)

    assert metrics.recall_at_5 == 0.0
    assert metrics.precision_at_5 == 0.0
    assert metrics.hit_at_5 == 0
    assert metrics.recall_at_10 == 1.0
    assert metrics.precision_at_10 == 0.2
    assert metrics.hit_at_10 == 1
    assert metrics.missed_evidence_at_10 == 0


def test_ground_truth_rejects_duplicate_case_and_evidence_ids() -> None:
    with pytest.raises(ValidationError, match="duplicates"):
        _case(relevant=["A", "A"])
    with pytest.raises(ValidationError, match="case_id must be unique"):
        _dataset(_case(), _case())


def test_ground_truth_allows_no_relevant_evidence_and_rejects_unknown_ids() -> None:
    case = RetrievalEvaluationCase(
        case_id="empty", requirement=_requirement(), relevant_evidence_ids=[]
    )
    assert case.relevant_evidence_ids == []
    with pytest.raises(ValueError, match="unknown evidence ID missing"):
        validate_ground_truth(_dataset(_case(relevant=["missing"])), _profile())


def test_v2_requires_unique_ground_truth_requirement_references() -> None:
    reference = GroundTruthRequirementReference(
        system_case_id="eval_job_001", requirement_label_id="gt_req_001"
    )
    case = _case()

    with pytest.raises(ValidationError, match="require ground_truth_requirement_ref"):
        RetrievalEvaluationDataset(
            evaluation_version="retrieval_v2",
            labeling_status="manually_labeled",
            cases=[case],
        )

    referenced_case = case.model_copy(update={"ground_truth_requirement_ref": reference})
    duplicate_reference = referenced_case.model_copy(update={"case_id": "ret-2"})
    with pytest.raises(ValidationError, match="ground_truth_requirement_ref must be unique"):
        RetrievalEvaluationDataset(
            evaluation_version="retrieval_v2",
            labeling_status="manually_labeled",
            cases=[referenced_case, duplicate_reference],
        )


def test_no_relevant_evidence_has_zero_missed_evidence() -> None:
    metrics = calculate_metrics([], ["A", "B"])

    assert metrics.has_relevant_evidence is False
    assert metrics.recall_at_5 == 0.0
    assert metrics.precision_at_5 == 0.0
    assert metrics.reciprocal_rank == 0.0
    assert metrics.hit_at_5 == 0
    assert metrics.missed_evidence == 0


def test_evaluator_uses_fake_retriever_and_macro_averages() -> None:
    class FakeRetriever:
        def retrieve(
            self,
            requirement: JobRequirement,
            profile: CandidateProfile,
            top_k: int = 5,
        ) -> list[EvidenceCandidate]:
            assert top_k == 10
            return [EvidenceCandidate(evidence_id="A", score=1)]

    result = evaluate_retriever(
        "Fake",
        FakeRetriever(),
        _dataset(_case("ret-1", ["A"]), _case("ret-2", ["A", "B"])),
        _profile(),
    )

    assert result.mean_recall_at_5 == pytest.approx(0.75)
    assert result.mean_precision_at_5 == 1.0
    assert result.mrr == 1.0
    assert result.hit_rate_at_5 == 1.0
    assert result.missed_evidence_rate == 0.0
    assert result.mean_recall_at_10 == pytest.approx(0.75)
    assert result.mean_precision_at_10 == 1.0
    assert result.hit_rate_at_10 == 1.0
    assert result.missed_evidence_rate_at_10 == 0.0
    assert result.number_of_cases == 2
    assert result.number_of_cases_with_relevant_evidence == 2


def test_evaluator_rejects_unlabeled_template() -> None:
    class FakeRetriever:
        def retrieve(
            self,
            requirement: JobRequirement,
            profile: CandidateProfile,
            top_k: int = 5,
        ) -> list[EvidenceCandidate]:
            return []

    dataset = _dataset(_case(relevant=[])).model_copy(
        update={"evaluation_version": "retrieval_v2", "labeling_status": "unlabeled"}
    )

    with pytest.raises(ValueError, match="still marked as unlabeled"):
        evaluate_retriever("Fake", FakeRetriever(), dataset, _profile())


def test_evaluator_excludes_no_evidence_cases_from_positive_macro_metrics() -> None:
    class FakeRetriever:
        def retrieve(
            self,
            requirement: JobRequirement,
            profile: CandidateProfile,
            top_k: int = 5,
        ) -> list[EvidenceCandidate]:
            return [EvidenceCandidate(evidence_id="X", score=1)]

    result = evaluate_retriever(
        "Fake",
        FakeRetriever(),
        _dataset(_case("positive", ["A"]), _case("no-evidence", [])),
        _profile(),
    )

    assert result.number_of_cases == 2
    assert result.number_of_cases_with_relevant_evidence == 1
    assert result.mean_recall_at_5 == 0.0
    assert result.hit_rate_at_5 == 0.0
    assert result.missed_evidence_rate == 1.0
    assert result.missed_evidence_rate_at_10 == 1.0


def test_category_aggregation_is_positive_only() -> None:
    class FakeRetriever:
        def retrieve(
            self,
            requirement: JobRequirement,
            profile: CandidateProfile,
            top_k: int = 5,
        ) -> list[EvidenceCandidate]:
            if requirement.category == RequirementCategory.TECHNOLOGY:
                return [EvidenceCandidate(evidence_id="A", score=1)]
            return []

    result = evaluate_retriever(
        "Fake",
        FakeRetriever(),
        _dataset(
            _case("technology-positive", ["A"]),
            _case("technology-negative", [], RequirementCategory.TECHNOLOGY),
            _case("experience-positive", ["A"], RequirementCategory.EXPERIENCE),
        ),
        _profile(),
    )

    categories = {category.category: category for category in result.categories}
    technology = categories[RequirementCategory.TECHNOLOGY.value]
    assert technology.number_of_cases == 2
    assert technology.number_of_positive_cases == 1
    assert technology.mean_recall_at_5 == 1.0
    assert technology.hit_rate_at_10 == 1.0
    experience = categories[RequirementCategory.EXPERIENCE.value]
    assert experience.number_of_cases == 1
    assert experience.number_of_positive_cases == 1
    assert experience.mean_recall_at_10 == 0.0


def test_miss_analysis_classifies_ranking_and_candidate_problems() -> None:
    class FakeRetriever:
        def retrieve(
            self,
            requirement: JobRequirement,
            profile: CandidateProfile,
            top_k: int = 5,
        ) -> list[EvidenceCandidate]:
            prefix = [EvidenceCandidate(evidence_id=f"X{index}", score=1) for index in range(5)]
            if requirement.normalized_name == "ranking":
                return [*prefix, EvidenceCandidate(evidence_id="A", score=0)]
            return prefix

    ranking_case = _case("ranking", ["A"]).model_copy(
        update={"requirement": _requirement().model_copy(update={"normalized_name": "ranking"})}
    )
    candidate_case = _case("candidate", ["A"])
    result = evaluate_retriever(
        "Fake", FakeRetriever(), _dataset(ranking_case, candidate_case), _profile()
    )

    assert result.miss_analysis.positive_cases_missed_at_5 == ["ranking", "candidate"]
    assert result.miss_analysis.ranking_problem_cases == ["ranking"]
    assert result.miss_analysis.candidate_or_representation_problem_cases == ["candidate"]


def test_evaluation_result_has_deterministic_machine_readable_structure(tmp_path: Path) -> None:
    class FakeRetriever:
        def retrieve(
            self,
            requirement: JobRequirement,
            profile: CandidateProfile,
            top_k: int = 5,
        ) -> list[EvidenceCandidate]:
            return [EvidenceCandidate(evidence_id="A", score=1)]

    result = evaluate_retriever("Keyword", FakeRetriever(), _dataset(_case()), _profile())
    run = RetrievalEvaluationRun(evaluation_version="retrieval_v1", top_k=10, results=[result])
    output_path = tmp_path / "result.json"

    save_evaluation_run(run, output_path)
    saved = json.loads(output_path.read_text(encoding="utf-8"))

    assert list(saved) == ["evaluation_version", "top_k", "results"]
    assert list(saved["results"][0]) == [
        "retriever_name",
        "number_of_cases",
        "number_of_cases_with_relevant_evidence",
        "mean_recall_at_5",
        "mean_precision_at_5",
        "mrr",
        "hit_rate_at_5",
        "missed_evidence_rate",
        "mean_recall_at_10",
        "mean_precision_at_10",
        "hit_rate_at_10",
        "missed_evidence_rate_at_10",
        "categories",
        "miss_analysis",
        "cases",
    ]
