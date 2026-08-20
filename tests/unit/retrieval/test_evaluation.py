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
    RetrievalEvaluationCase,
    RetrievalEvaluationDataset,
    calculate_metrics,
    evaluate_retriever,
    validate_ground_truth,
)


def _requirement() -> JobRequirement:
    return JobRequirement(
        requirement_id="req-1",
        description="AWS pipelines",
        normalized_name="AWS Pipelines",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="AWS pipelines",
    )


def _case(case_id: str = "ret-1", relevant: list[str] | None = None) -> RetrievalEvaluationCase:
    return RetrievalEvaluationCase(
        case_id=case_id,
        requirement=_requirement(),
        relevant_evidence_ids=relevant or ["A"],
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


def test_ground_truth_rejects_duplicate_case_and_evidence_ids() -> None:
    with pytest.raises(ValidationError, match="duplicates"):
        _case(relevant=["A", "A"])
    with pytest.raises(ValidationError, match="case_id must be unique"):
        _dataset(_case(), _case())


def test_ground_truth_rejects_empty_or_unknown_evidence_ids() -> None:
    with pytest.raises(ValidationError):
        RetrievalEvaluationCase(
            case_id="empty", requirement=_requirement(), relevant_evidence_ids=[]
        )
    with pytest.raises(ValueError, match="unknown evidence ID missing"):
        validate_ground_truth(_dataset(_case(relevant=["missing"])), _profile())


def test_evaluator_uses_fake_retriever_and_macro_averages() -> None:
    class FakeRetriever:
        def retrieve(
            self,
            requirement: JobRequirement,
            profile: CandidateProfile,
            top_k: int = 5,
        ) -> list[EvidenceCandidate]:
            assert top_k == 5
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
