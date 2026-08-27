"""Reproducible evaluation of the existing evidence matcher."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, Field, model_validator

from application_agent.domain.enums import MatchStatus
from application_agent.domain.models import (
    CandidateProfile,
    EvidenceCandidate,
    JobRequirement,
    RequirementMatch,
)
from application_agent.errors import InvalidStructuredOutputError
from application_agent.evidence_matcher import POSITIVE_STATUSES
from application_agent.retrieval.evaluation import GroundTruthRequirementReference


class MatchingEvaluationCase(BaseModel):
    case_id: str = Field(min_length=1)
    ground_truth_requirement_ref: GroundTruthRequirementReference
    requirement: JobRequirement
    relevant_evidence_ids: list[str] = Field(default_factory=list)
    expected_match_status: MatchStatus | None = None
    human_note: str | None = None

    @model_validator(mode="after")
    def evidence_ids_are_unique(self) -> MatchingEvaluationCase:
        if len(self.relevant_evidence_ids) != len(set(self.relevant_evidence_ids)):
            raise ValueError("relevant_evidence_ids must not contain duplicates")
        return self


class MatchingEvaluationDataset(BaseModel):
    evaluation_version: Literal["matching_v1"]
    labeling_status: str = Field(min_length=1)
    notes: str | None = None
    cases: list[MatchingEvaluationCase]

    @model_validator(mode="after")
    def dataset_is_consistent(self) -> MatchingEvaluationDataset:
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("case_id must be unique")
        if "unlabeled" not in self.labeling_status.casefold() and any(
            case.expected_match_status is None for case in self.cases
        ):
            raise ValueError("Labeled matching datasets require expected_match_status")
        return self


class MatchingCandidateCase(BaseModel):
    case_id: str = Field(min_length=1)
    candidate_evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def candidate_ids_are_unique(self) -> MatchingCandidateCase:
        if len(self.candidate_evidence_ids) != len(set(self.candidate_evidence_ids)):
            raise ValueError("candidate_evidence_ids must not contain duplicates")
        return self


class MatchingCandidateDataset(BaseModel):
    candidate_source: Literal["oracle", "explicit"] = "explicit"
    configuration_name: str = Field(min_length=1)
    retriever_name: str = Field(default="unspecified", min_length=1)
    candidate_depth: int = Field(ge=1)
    number_of_cases: int = Field(default=0, ge=0)
    cases: list[MatchingCandidateCase]

    @model_validator(mode="after")
    def case_ids_are_unique(self) -> MatchingCandidateDataset:
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("candidate case_id must be unique")
        if self.candidate_source == "explicit" and any(
            len(case.candidate_evidence_ids) > self.candidate_depth for case in self.cases
        ):
            raise ValueError("candidate_evidence_ids must not exceed candidate_depth")
        if self.number_of_cases not in (0, len(self.cases)):
            raise ValueError("number_of_cases must equal the number of candidate cases")
        self.number_of_cases = len(self.cases)
        return self


class MatcherProtocol(Protocol):
    def match(
        self,
        requirement: JobRequirement,
        candidates: list[EvidenceCandidate],
        profile: CandidateProfile,
    ) -> RequirementMatch: ...


class MatchingCaseResult(BaseModel):
    case_id: str
    expected_status: MatchStatus
    predicted_status: MatchStatus | None = None
    candidate_evidence_ids: list[str]
    used_evidence_ids: list[str] = Field(default_factory=list)
    status_correct: bool | None = None
    positive_decision: bool | None = None
    positive_decision_supported: bool | None = None
    error_type: Literal["parse", "execution"] | None = None
    error_detail: str | None = None


class StatusConfusion(BaseModel):
    expected_status: MatchStatus
    predicted_status: MatchStatus
    case_ids: list[str]


class MatchingEvaluationRun(BaseModel):
    evaluation_version: Literal["matching_v1"]
    candidate_source: Literal["oracle", "explicit"]
    candidate_configuration: str
    candidate_depth: int
    unsupported_match_definition: str
    number_of_cases: int = Field(ge=0)
    number_of_evaluated_cases: int = Field(ge=0)
    number_of_parse_errors: int = Field(ge=0)
    number_of_execution_errors: int = Field(ge=0)
    status_accuracy: float = Field(ge=0, le=1)
    unsupported_match_rate: float = Field(ge=0, le=1)
    confusion_matrix: dict[str, dict[str, int]]
    false_positive_matches: list[str]
    false_negative_matches: list[str]
    status_confusions: list[StatusConfusion]
    unsupported_positive_matches: list[str]
    cases: list[MatchingCaseResult]


UNSUPPORTED_MATCH_DEFINITION = (
    "A predicted VERIFIED, PARTIALLY_VERIFIED, or INFERRED match is unsupported when "
    "its used evidence IDs are empty or are not all covered by the manually labeled "
    "relevant_evidence_ids."
)
MATCHER_CANDIDATE_LIMIT = 5


def build_oracle_candidates(dataset: MatchingEvaluationDataset) -> MatchingCandidateDataset:
    """Use manual retrieval relevance labels to isolate matcher quality."""
    return MatchingCandidateDataset(
        candidate_source="oracle",
        configuration_name="oracle_ground_truth",
        retriever_name="oracle",
        candidate_depth=MATCHER_CANDIDATE_LIMIT,
        cases=[
            MatchingCandidateCase(
                case_id=case.case_id,
                candidate_evidence_ids=case.relevant_evidence_ids,
            )
            for case in dataset.cases
        ],
    )


def evaluate_matching(
    matcher: MatcherProtocol,
    dataset: MatchingEvaluationDataset,
    candidates: MatchingCandidateDataset,
    profile: CandidateProfile,
) -> MatchingEvaluationRun:
    if "unlabeled" in dataset.labeling_status.casefold() or any(
        case.expected_match_status is None for case in dataset.cases
    ):
        raise ValueError("Matching dataset is still unlabeled")
    candidate_ids_by_case = {case.case_id: case.candidate_evidence_ids for case in candidates.cases}
    dataset_case_ids = {case.case_id for case in dataset.cases}
    if set(candidate_ids_by_case) != dataset_case_ids:
        raise ValueError("Candidate dataset must contain exactly the matching evaluation case IDs")
    results: list[MatchingCaseResult] = []
    for case in dataset.cases:
        expected_status = case.expected_match_status
        if expected_status is None:
            raise ValueError("Matching dataset is still unlabeled")
        candidate_ids = candidate_ids_by_case[case.case_id]
        if len(candidate_ids) > MATCHER_CANDIDATE_LIMIT:
            results.append(
                MatchingCaseResult(
                    case_id=case.case_id,
                    expected_status=expected_status,
                    candidate_evidence_ids=candidate_ids,
                    error_type="execution",
                    error_detail=(
                        "ConfigurationError: candidate list contains "
                        f"{len(candidate_ids)} evidences; the existing EvidenceMatcher limit is "
                        f"{MATCHER_CANDIDATE_LIMIT}"
                    ),
                )
            )
            continue
        evidence_candidates = [
            EvidenceCandidate(
                evidence_id=evidence_id,
                score=len(candidate_ids) - rank,
                reasons=["Explicit matching-evaluation candidate ranking"],
            )
            for rank, evidence_id in enumerate(candidate_ids)
        ]
        try:
            match = matcher.match(case.requirement, evidence_candidates, profile)
        except InvalidStructuredOutputError as error:
            results.append(
                _error_result(case.case_id, expected_status, candidate_ids, "parse", error)
            )
            continue
        except Exception as error:
            results.append(
                _error_result(case.case_id, expected_status, candidate_ids, "execution", error)
            )
            continue

        positive = match.status in POSITIVE_STATUSES
        used_ids = set(match.evidence_ids)
        supported = bool(used_ids) and used_ids.issubset(case.relevant_evidence_ids)
        results.append(
            MatchingCaseResult(
                case_id=case.case_id,
                expected_status=expected_status,
                predicted_status=match.status,
                candidate_evidence_ids=candidate_ids,
                used_evidence_ids=match.evidence_ids,
                status_correct=match.status is expected_status,
                positive_decision=positive,
                positive_decision_supported=supported if positive else None,
            )
        )

    return _aggregate(dataset, candidates, results)


def _error_result(
    case_id: str,
    expected_status: MatchStatus,
    candidate_ids: list[str],
    error_type: Literal["parse", "execution"],
    error: Exception,
) -> MatchingCaseResult:
    return MatchingCaseResult(
        case_id=case_id,
        expected_status=expected_status,
        candidate_evidence_ids=candidate_ids,
        error_type=error_type,
        error_detail=f"{type(error).__name__}: {error}",
    )


def _aggregate(
    dataset: MatchingEvaluationDataset,
    candidates: MatchingCandidateDataset,
    results: list[MatchingCaseResult],
) -> MatchingEvaluationRun:
    statuses = list(MatchStatus)
    confusion_matrix = {
        expected.value: {predicted.value: 0 for predicted in statuses} for expected in statuses
    }
    evaluated = [result for result in results if result.predicted_status is not None]
    for result in evaluated:
        predicted_status = result.predicted_status
        if predicted_status is not None:
            confusion_matrix[result.expected_status.value][predicted_status.value] += 1
    positive_predictions = [result for result in evaluated if result.positive_decision]
    unsupported = [
        result for result in positive_predictions if result.positive_decision_supported is False
    ]
    false_positives = [
        result.case_id
        for result in evaluated
        if result.positive_decision and result.expected_status not in POSITIVE_STATUSES
    ]
    false_negatives = [
        result.case_id
        for result in evaluated
        if not result.positive_decision and result.expected_status in POSITIVE_STATUSES
    ]
    confusion_groups: dict[tuple[MatchStatus, MatchStatus], list[str]] = {}
    for result in evaluated:
        if not result.status_correct and result.predicted_status is not None:
            confusion_groups.setdefault(
                (result.expected_status, result.predicted_status), []
            ).append(result.case_id)
    return MatchingEvaluationRun(
        evaluation_version="matching_v1",
        candidate_source=candidates.candidate_source,
        candidate_configuration=candidates.configuration_name,
        candidate_depth=candidates.candidate_depth,
        unsupported_match_definition=UNSUPPORTED_MATCH_DEFINITION,
        number_of_cases=len(dataset.cases),
        number_of_evaluated_cases=len(evaluated),
        number_of_parse_errors=sum(result.error_type == "parse" for result in results),
        number_of_execution_errors=sum(result.error_type == "execution" for result in results),
        status_accuracy=(
            sum(result.status_correct is True for result in evaluated) / len(evaluated)
            if evaluated
            else 0.0
        ),
        unsupported_match_rate=(
            len(unsupported) / len(positive_predictions) if positive_predictions else 0.0
        ),
        confusion_matrix=confusion_matrix,
        false_positive_matches=false_positives,
        false_negative_matches=false_negatives,
        status_confusions=[
            StatusConfusion(
                expected_status=expected,
                predicted_status=predicted,
                case_ids=case_ids,
            )
            for (expected, predicted), case_ids in sorted(
                confusion_groups.items(), key=lambda item: (item[0][0].value, item[0][1].value)
            )
        ],
        unsupported_positive_matches=[result.case_id for result in unsupported],
        cases=results,
    )


def save_matching_evaluation_run(run: MatchingEvaluationRun, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(run.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
