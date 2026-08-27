from __future__ import annotations

from application_agent.domain.enums import (
    MatchStatus,
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import (
    CandidateProfile,
    EvidenceCandidate,
    ExperienceEvidence,
    JobRequirement,
    RequirementMatch,
    RolePreferences,
)
from application_agent.errors import InvalidStructuredOutputError
from application_agent.matching.evaluation import (
    MatchingCandidateCase,
    MatchingCandidateDataset,
    MatchingEvaluationCase,
    MatchingEvaluationDataset,
    build_oracle_candidates,
    evaluate_matching,
)
from application_agent.retrieval.evaluation import GroundTruthRequirementReference


def _requirement(case_id: str) -> JobRequirement:
    return JobRequirement(
        requirement_id=case_id,
        description=case_id,
        normalized_name=case_id,
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1,
        source_text=case_id,
    )


def _case(
    case_id: str,
    expected: MatchStatus | None,
    relevant: list[str] | None = None,
) -> MatchingEvaluationCase:
    return MatchingEvaluationCase(
        case_id=case_id,
        ground_truth_requirement_ref=GroundTruthRequirementReference(
            system_case_id="eval_job_001", requirement_label_id="gt_req_001"
        ),
        requirement=_requirement(case_id),
        relevant_evidence_ids=relevant or [],
        expected_match_status=expected,
    )


def _dataset(*cases: MatchingEvaluationCase, labeled: bool = True) -> MatchingEvaluationDataset:
    return MatchingEvaluationDataset(
        evaluation_version="matching_v1",
        labeling_status="labeled" if labeled else "unlabeled",
        cases=list(cases),
    )


def _candidates(values: dict[str, list[str]]) -> MatchingCandidateDataset:
    return MatchingCandidateDataset(
        configuration_name="explicit-test",
        candidate_depth=5,
        cases=[
            MatchingCandidateCase(case_id=case_id, candidate_evidence_ids=evidence_ids)
            for case_id, evidence_ids in values.items()
        ],
    )


def _profile() -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Profile",
        role_preferences=RolePreferences(),
        evidence_items=[
            ExperienceEvidence(
                evidence_id=evidence_id,
                claim=evidence_id,
                context="test",
                source_reference="test",
                verification_status=VerificationStatus.VERIFIED,
            )
            for evidence_id in ("A", "B", "X")
        ],
    )


class FakeMatcher:
    def __init__(
        self,
        outputs: dict[str, tuple[MatchStatus, list[str]] | Exception],
    ) -> None:
        self.outputs = outputs

    def match(
        self,
        requirement: JobRequirement,
        candidates: list[EvidenceCandidate],
        profile: CandidateProfile,
    ) -> RequirementMatch:
        output = self.outputs[requirement.requirement_id]
        if isinstance(output, Exception):
            raise output
        status, evidence_ids = output
        return RequirementMatch(
            requirement_id=requirement.requirement_id,
            status=status,
            evidence_ids=evidence_ids,
            confidence=1,
            explanation="test",
            transfer_reasoning="test" if status is MatchStatus.INFERRED else None,
        )


def test_correct_and_supported_positive_match() -> None:
    dataset = _dataset(_case("correct", MatchStatus.VERIFIED, ["A"]))
    run = evaluate_matching(
        FakeMatcher({"correct": (MatchStatus.VERIFIED, ["A"])}),
        dataset,
        _candidates({"correct": ["A"]}),
        _profile(),
    )

    result = run.cases[0]
    assert result.status_correct is True
    assert result.positive_decision is True
    assert result.positive_decision_supported is True
    assert run.status_accuracy == 1.0
    assert run.unsupported_match_rate == 0.0


def test_wrong_status_and_unsupported_positive_match() -> None:
    dataset = _dataset(_case("wrong", MatchStatus.UNSUPPORTED, ["A"]))
    run = evaluate_matching(
        FakeMatcher({"wrong": (MatchStatus.VERIFIED, ["X"])}),
        dataset,
        _candidates({"wrong": ["X"]}),
        _profile(),
    )

    result = run.cases[0]
    assert result.status_correct is False
    assert result.positive_decision_supported is False
    assert run.false_positive_matches == ["wrong"]
    assert run.unsupported_positive_matches == ["wrong"]
    assert run.unsupported_match_rate == 1.0


def test_empty_evidence_list_can_be_evaluated_as_unsupported() -> None:
    dataset = _dataset(_case("empty", MatchStatus.UNSUPPORTED))
    run = evaluate_matching(
        FakeMatcher({"empty": (MatchStatus.UNSUPPORTED, [])}),
        dataset,
        _candidates({"empty": []}),
        _profile(),
    )

    assert run.cases[0].used_evidence_ids == []
    assert run.cases[0].status_correct is True
    assert run.cases[0].positive_decision_supported is None


def test_oracle_mode_uses_manual_relevant_evidence_without_retrieval() -> None:
    dataset = _dataset(
        _case("positive", MatchStatus.VERIFIED, ["A", "B"]),
        _case("no-evidence", MatchStatus.UNSUPPORTED),
    )
    oracle = build_oracle_candidates(dataset)

    run = evaluate_matching(
        FakeMatcher(
            {
                "positive": (MatchStatus.VERIFIED, ["A"]),
                "no-evidence": (MatchStatus.UNSUPPORTED, []),
            }
        ),
        dataset,
        oracle,
        _profile(),
    )

    assert oracle.candidate_source == "oracle"
    assert oracle.configuration_name == "oracle_ground_truth"
    assert oracle.candidate_depth == 5
    assert [case.candidate_evidence_ids for case in oracle.cases] == [["A", "B"], []]
    assert run.candidate_source == "oracle"
    assert run.status_accuracy == 1.0
    assert run.number_of_execution_errors == 0


def test_oracle_case_above_matcher_limit_is_configuration_execution_error() -> None:
    relevant_ids = [f"evidence-{index}" for index in range(6)]
    dataset = _dataset(_case("too-many", MatchStatus.VERIFIED, relevant_ids))

    run = evaluate_matching(
        FakeMatcher({}),
        dataset,
        build_oracle_candidates(dataset),
        _profile(),
    )

    assert run.number_of_evaluated_cases == 0
    assert run.number_of_execution_errors == 1
    assert run.cases[0].error_type == "execution"
    assert run.cases[0].error_detail is not None
    assert "ConfigurationError" in run.cases[0].error_detail
    assert "limit is 5" in run.cases[0].error_detail


def test_unlabeled_case_is_rejected_before_matcher_execution() -> None:
    dataset = _dataset(_case("unlabeled", None), labeled=False)

    try:
        evaluate_matching(FakeMatcher({}), dataset, _candidates({}), _profile())
    except ValueError as error:
        assert "still unlabeled" in str(error)
    else:
        raise AssertionError("unlabeled dataset was evaluated")


def test_confusion_matrix_and_aggregation() -> None:
    dataset = _dataset(
        _case("correct", MatchStatus.VERIFIED, ["A"]),
        _case("false-negative", MatchStatus.PARTIALLY_VERIFIED, ["B"]),
        _case("conflicting", MatchStatus.CONFLICTING, ["B"]),
        _case("parse-error", MatchStatus.UNSUPPORTED),
        _case("execution-error", MatchStatus.UNSUPPORTED),
    )
    matcher = FakeMatcher(
        {
            "correct": (MatchStatus.VERIFIED, ["A"]),
            "false-negative": (MatchStatus.UNSUPPORTED, []),
            "conflicting": (MatchStatus.INFERRED, ["X"]),
            "parse-error": InvalidStructuredOutputError("invalid output"),
            "execution-error": RuntimeError("failed"),
        }
    )

    run = evaluate_matching(
        matcher,
        dataset,
        _candidates({case.case_id: [] for case in dataset.cases}),
        _profile(),
    )

    assert run.number_of_cases == 5
    assert run.number_of_evaluated_cases == 3
    assert run.number_of_parse_errors == 1
    assert run.number_of_execution_errors == 1
    assert run.status_accuracy == 1 / 3
    assert run.confusion_matrix[MatchStatus.VERIFIED.value][MatchStatus.VERIFIED.value] == 1
    assert (
        run.confusion_matrix[MatchStatus.PARTIALLY_VERIFIED.value][MatchStatus.UNSUPPORTED.value]
        == 1
    )
    assert run.confusion_matrix[MatchStatus.CONFLICTING.value][MatchStatus.INFERRED.value] == 1
    assert run.false_negative_matches == ["false-negative"]
    assert run.false_positive_matches == ["conflicting"]
    assert len(run.status_confusions) == 2
