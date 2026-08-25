"""Deterministic, atomic alignment and metrics for requirement extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from functools import cache

from pydantic import BaseModel, Field

from application_agent.domain.models import JobRequirement
from application_agent.evaluation.models import ExpectedRequirement, LabelDecision

SOURCE_TOKEN_OVERLAP_THRESHOLD = 0.6
ATOMIC_CONTENT_THRESHOLD = 0.6
ATOMIC_CONTAINMENT_SCORE = 0.9
DIRECTIONAL_COVERAGE_THRESHOLD = 0.75
TOKEN_OVERLAP_THRESHOLD = SOURCE_TOKEN_OVERLAP_THRESHOLD
_TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)
_SCORE_EPSILON = 1e-12
_COVERAGE_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "bei",
        "das",
        "der",
        "die",
        "ein",
        "eine",
        "for",
        "für",
        "im",
        "in",
        "mit",
        "of",
        "on",
        "or",
        "our",
        "the",
        "to",
        "und",
        "unser",
        "unsere",
        "unseren",
        "von",
        "with",
        "zu",
    }
)
_GENERIC_REQUIREMENT_TOKENS = _COVERAGE_STOP_WORDS | frozenset(
    {
        "abilities",
        "ability",
        "competence",
        "competences",
        "erfahrung",
        "experience",
        "experienced",
        "familiar",
        "familiarity",
        "fähigkeit",
        "fähigkeiten",
        "kenntnis",
        "kenntnisse",
        "knowledge",
        "kompetenz",
        "kompetenzen",
        "skill",
        "skills",
        "vertraut",
        "vertrautheit",
    }
)


class SourceMatchKind(StrEnum):
    EXACT = "EXACT"
    CONTAINMENT = "CONTAINMENT"
    TOKEN_OVERLAP = "TOKEN_OVERLAP"


class RequirementMatchKind(StrEnum):
    """Atomic-content match kind; never a statement about source equality."""

    EXACT = "EXACT"
    CONTAINMENT = "CONTAINMENT"
    TOKEN_OVERLAP = "TOKEN_OVERLAP"
    TOKEN_PREFIX_OVERLAP = "TOKEN_PREFIX_OVERLAP"
    DIRECTIONAL_COVERAGE = "DIRECTIONAL_COVERAGE"
    CHARACTER_NGRAM = "CHARACTER_NGRAM"
    SINGLETON_SOURCE_FALLBACK = "SINGLETON_SOURCE_FALLBACK"


class SourceCoverageMetrics(BaseModel):
    source_ground_truth_count: int = Field(ge=0)
    source_prediction_count: int = Field(ge=0)
    covered_ground_truth_source_count: int = Field(ge=0)
    covered_prediction_source_count: int = Field(ge=0)
    source_recall: float = Field(ge=0.0, le=1.0)
    source_precision: float = Field(ge=0.0, le=1.0)


class RequirementAlignment(BaseModel):
    expected: ExpectedRequirement
    predicted: JobRequirement
    source_match_kind: SourceMatchKind
    source_score: float = Field(ge=0.0, le=1.0)
    match_kind: RequirementMatchKind
    score: float = Field(ge=0.0, le=1.0)


class RequirementAlignmentResult(BaseModel):
    matches: list[RequirementAlignment]
    unmatched_expected: list[ExpectedRequirement]
    unmatched_predicted: list[JobRequirement]
    source_coverage: SourceCoverageMetrics


class RequirementExtractionMetrics(BaseModel):
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    category_accuracy: float = Field(ge=0.0, le=1.0)
    obligation_accuracy: float = Field(ge=0.0, le=1.0)
    hallucinated_requirement_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    hallucinated_requirement_count: int | None = Field(default=None, ge=0)
    score_ground_truth_count: int = Field(ge=0)
    review_only_ground_truth_count: int = Field(ge=0)
    excluded_ground_truth_count: int = Field(ge=0)
    score_alignment: RequirementAlignmentResult
    review_only_alignment: RequirementAlignmentResult


@dataclass(frozen=True)
class _Candidate:
    source_kind: SourceMatchKind
    source_score: float
    atomic_kind: RequirementMatchKind
    atomic_score: float


def _normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _lexical_text(text: str) -> str:
    return " ".join(_TOKEN_PATTERN.findall(text.casefold()))


def _token_overlap(left: str, right: str) -> float:
    left_tokens = set(_TOKEN_PATTERN.findall(left))
    right_tokens = set(_TOKEN_PATTERN.findall(right))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _character_ngram_similarity(left: str, right: str, size: int = 3) -> float:
    def ngrams(value: str) -> set[str]:
        padded = f"  {value}  "
        return {padded[index : index + size] for index in range(len(padded) - size + 1)}

    left_ngrams = ngrams(_lexical_text(left))
    right_ngrams = ngrams(_lexical_text(right))
    if not left_ngrams or not right_ngrams:
        return 0.0
    return 2 * len(left_ngrams & right_ngrams) / (len(left_ngrams) + len(right_ngrams))


def _tokens_match(left: str, right: str) -> bool:
    return left == right or (min(len(left), len(right)) >= 6 and left[:6] == right[:6])


def _token_prefix_overlap(left: str, right: str) -> float:
    """Dice overlap where inflected words share an exact prefix of at least six chars."""
    left_tokens = _TOKEN_PATTERN.findall(left.casefold())
    right_tokens = _TOKEN_PATTERN.findall(right.casefold())
    unused = set(range(len(right_tokens)))
    matches = 0
    for left_token in left_tokens:
        compatible = next(
            (index for index in sorted(unused) if _tokens_match(left_token, right_tokens[index])),
            None,
        )
        if compatible is not None:
            matches += 1
            unused.remove(compatible)
    denominator = len(left_tokens) + len(right_tokens)
    return 2 * matches / denominator if denominator else 0.0


def _directional_expected_coverage(expected: str, predicted: str) -> float | None:
    """Return matched relevant expected tokens divided by relevant expected tokens.

    Prediction-only tokens never enter the denominator. Coverage is unavailable for fewer
    than two relevant expected tokens so generic single-token atoms cannot gain a loose match.
    """
    expected_tokens = [
        token
        for token in _TOKEN_PATTERN.findall(expected.casefold())
        if token not in _COVERAGE_STOP_WORDS
    ]
    if len(expected_tokens) < 2:
        return None
    predicted_tokens = _TOKEN_PATTERN.findall(predicted.casefold())
    unused = set(range(len(predicted_tokens)))
    matched = 0
    for expected_token in expected_tokens:
        compatible = next(
            (
                index
                for index in sorted(unused)
                if _tokens_match(expected_token, predicted_tokens[index])
            ),
            None,
        )
        if compatible is not None:
            matched += 1
            unused.remove(compatible)
    return matched / len(expected_tokens)


def _has_distinctive_expected_match(expected: str, predicted: str) -> bool:
    """Require lexical support beyond generic requirement wording when available."""
    distinctive_expected = [
        token
        for token in _TOKEN_PATTERN.findall(expected.casefold())
        if token not in _GENERIC_REQUIREMENT_TOKENS
    ]
    if not distinctive_expected:
        return True
    predicted_tokens = _TOKEN_PATTERN.findall(predicted.casefold())
    return any(
        _tokens_match(expected_token, predicted_token)
        for expected_token in distinctive_expected
        for predicted_token in predicted_tokens
    )


def _source_match(left: str, right: str) -> tuple[SourceMatchKind, float] | None:
    left_normalized = _normalize_text(left)
    right_normalized = _normalize_text(right)
    if left_normalized == right_normalized:
        return SourceMatchKind.EXACT, 1.0
    if left_normalized in right_normalized or right_normalized in left_normalized:
        return (
            SourceMatchKind.CONTAINMENT,
            min(len(left_normalized), len(right_normalized))
            / max(len(left_normalized), len(right_normalized)),
        )
    overlap = _token_overlap(left_normalized, right_normalized)
    if overlap >= SOURCE_TOKEN_OVERLAP_THRESHOLD:
        return SourceMatchKind.TOKEN_OVERLAP, overlap
    return None


def _atomic_match(
    alignment_text: str, predicted: JobRequirement
) -> tuple[RequirementMatchKind, float] | None:
    """Compare alignment text to description/name with a documented lexical cascade.

    Normalized exact equality scores 1.0. Containment scores 0.9. Otherwise set-token
    Jaccard, six-character-prefix token Dice, directional expected-token coverage, and
    character-trigram Dice are tried in that order. Each loose method must match at least one
    expected token outside ``_GENERIC_REQUIREMENT_TOKENS`` whenever such a token exists.
    Directional coverage has its own explicit threshold and is disabled for fewer than two
    relevant expected tokens. The first qualifying method wins; its numeric score becomes the
    edge weight used by maximum-weight matching.
    """
    expected_text = _normalize_text(alignment_text)
    priority = {
        RequirementMatchKind.EXACT: 0,
        RequirementMatchKind.CONTAINMENT: 1,
        RequirementMatchKind.TOKEN_OVERLAP: 2,
        RequirementMatchKind.TOKEN_PREFIX_OVERLAP: 3,
        RequirementMatchKind.DIRECTIONAL_COVERAGE: 4,
        RequirementMatchKind.CHARACTER_NGRAM: 5,
    }
    candidates: list[tuple[float, int, RequirementMatchKind]] = []
    for alternative in (predicted.description, predicted.normalized_name):
        predicted_text = _normalize_text(alternative)
        if expected_text == predicted_text:
            candidates.append((1.0, 0, RequirementMatchKind.EXACT))
            continue
        if expected_text in predicted_text or predicted_text in expected_text:
            candidates.append((ATOMIC_CONTAINMENT_SCORE, 1, RequirementMatchKind.CONTAINMENT))
        has_distinctive_match = _has_distinctive_expected_match(expected_text, predicted_text)
        token_score = _token_overlap(expected_text, predicted_text)
        if token_score >= ATOMIC_CONTENT_THRESHOLD and has_distinctive_match:
            candidates.append((token_score, 2, RequirementMatchKind.TOKEN_OVERLAP))
        prefix_score = _token_prefix_overlap(expected_text, predicted_text)
        if prefix_score >= ATOMIC_CONTENT_THRESHOLD and has_distinctive_match:
            candidates.append((prefix_score, 3, RequirementMatchKind.TOKEN_PREFIX_OVERLAP))
        directional_score = _directional_expected_coverage(expected_text, predicted_text)
        if (
            directional_score is not None
            and directional_score >= DIRECTIONAL_COVERAGE_THRESHOLD
            and has_distinctive_match
        ):
            candidates.append((directional_score, 4, RequirementMatchKind.DIRECTIONAL_COVERAGE))
        character_score = _character_ngram_similarity(expected_text, predicted_text)
        if character_score >= ATOMIC_CONTENT_THRESHOLD and has_distinctive_match:
            candidates.append((character_score, 5, RequirementMatchKind.CHARACTER_NGRAM))
    if not candidates:
        return None
    score, _, kind = min(candidates, key=lambda item: (priority[item[2]], -item[0]))
    return kind, score


def _is_better(
    candidate: tuple[float, tuple[tuple[int, int], ...]],
    current: tuple[float, tuple[tuple[int, int], ...]],
) -> bool:
    if candidate[0] > current[0] + _SCORE_EPSILON:
        return True
    if abs(candidate[0] - current[0]) <= _SCORE_EPSILON:
        if len(candidate[1]) != len(current[1]):
            return len(candidate[1]) > len(current[1])
        return candidate[1] < current[1]
    return False


def _maximum_weight_pairs(
    expected_indices: tuple[int, ...],
    predicted_indices: tuple[int, ...],
    candidates: dict[tuple[int, int], _Candidate],
) -> tuple[tuple[int, int], ...]:
    """Compute exact maximum weight; equal solutions use stable input indices."""
    predicted_positions = {value: index for index, value in enumerate(predicted_indices)}

    @cache
    def solve(position: int, used: int) -> tuple[float, tuple[tuple[int, int], ...]]:
        if position == len(expected_indices):
            return 0.0, ()
        expected_index = expected_indices[position]
        best = solve(position + 1, used)
        for predicted_index in predicted_indices:
            bit = 1 << predicted_positions[predicted_index]
            edge = candidates.get((expected_index, predicted_index))
            if edge is None or used & bit:
                continue
            remainder_score, remainder_pairs = solve(position + 1, used | bit)
            option = (
                edge.atomic_score + remainder_score,
                ((expected_index, predicted_index), *remainder_pairs),
            )
            if _is_better(option, best):
                best = option
        return best

    return solve(0, 0)[1]


def _source_coverage(
    expected: list[ExpectedRequirement],
    predicted: list[JobRequirement],
    covered_expected: set[str],
    covered_predicted: set[str],
) -> SourceCoverageMetrics:
    expected_sources = {_normalize_text(item.source_text) for item in expected}
    predicted_sources = {_normalize_text(item.source_text) for item in predicted}
    return SourceCoverageMetrics(
        source_ground_truth_count=len(expected_sources),
        source_prediction_count=len(predicted_sources),
        covered_ground_truth_source_count=len(covered_expected),
        covered_prediction_source_count=len(covered_predicted),
        source_recall=len(covered_expected) / len(expected_sources) if expected_sources else 0.0,
        source_precision=(
            len(covered_predicted) / len(predicted_sources) if predicted_sources else 0.0
        ),
    )


def align_requirements(
    expected_requirements: list[ExpectedRequirement],
    predicted_requirements: list[JobRequirement],
) -> RequirementAlignmentResult:
    """Align atomic content after a deterministic source-provenance gate.

    A singleton without ``alignment_text`` uses an explicitly named source fallback.
    Shared-source groups do not: their audit requires atomic alignment text.
    """
    source_groups: dict[str, list[int]] = {}
    for index, expected in enumerate(expected_requirements):
        source_groups.setdefault(_normalize_text(expected.source_text), []).append(index)

    source_priority = {
        SourceMatchKind.EXACT: 0,
        SourceMatchKind.CONTAINMENT: 1,
        SourceMatchKind.TOKEN_OVERLAP: 2,
    }
    assignments: dict[str, list[tuple[int, SourceMatchKind, float]]] = {
        source: [] for source in source_groups
    }
    covered_prediction_sources: set[str] = set()
    for predicted_index, predicted in enumerate(predicted_requirements):
        possible: list[tuple[int, float, int, str, SourceMatchKind]] = []
        for group_index, (source, indices) in enumerate(source_groups.items()):
            match = _source_match(
                expected_requirements[indices[0]].source_text, predicted.source_text
            )
            if match is not None:
                kind, score = match
                possible.append((source_priority[kind], -score, group_index, source, kind))
        if possible:
            _, negative_score, _, source, kind = min(possible)
            assignments[source].append((predicted_index, kind, -negative_score))
            covered_prediction_sources.add(_normalize_text(predicted.source_text))

    candidates: dict[tuple[int, int], _Candidate] = {}
    pairs: list[tuple[int, int]] = []
    covered_expected_sources: set[str] = set()
    for source, expected_indices in source_groups.items():
        assigned = assignments[source]
        if assigned:
            covered_expected_sources.add(source)
        singleton = len(expected_indices) == 1
        for expected_index in expected_indices:
            expected = expected_requirements[expected_index]
            for predicted_index, source_kind, source_score in assigned:
                atomic = (
                    _atomic_match(expected.alignment_text, predicted_requirements[predicted_index])
                    if expected.alignment_text is not None
                    else (
                        (RequirementMatchKind.SINGLETON_SOURCE_FALLBACK, source_score)
                        if singleton
                        else None
                    )
                )
                if atomic is not None:
                    candidates[(expected_index, predicted_index)] = _Candidate(
                        source_kind, source_score, atomic[0], atomic[1]
                    )
        pairs.extend(
            _maximum_weight_pairs(
                tuple(expected_indices), tuple(item[0] for item in assigned), candidates
            )
        )

    pairs.sort()
    matched_expected = {item[0] for item in pairs}
    matched_predicted = {item[1] for item in pairs}
    matches = [
        RequirementAlignment(
            expected=expected_requirements[expected_index],
            predicted=predicted_requirements[predicted_index],
            source_match_kind=candidates[(expected_index, predicted_index)].source_kind,
            source_score=candidates[(expected_index, predicted_index)].source_score,
            match_kind=candidates[(expected_index, predicted_index)].atomic_kind,
            score=candidates[(expected_index, predicted_index)].atomic_score,
        )
        for expected_index, predicted_index in pairs
    ]
    return RequirementAlignmentResult(
        matches=matches,
        unmatched_expected=[
            item
            for index, item in enumerate(expected_requirements)
            if index not in matched_expected
        ],
        unmatched_predicted=[
            item
            for index, item in enumerate(predicted_requirements)
            if index not in matched_predicted
        ],
        source_coverage=_source_coverage(
            expected_requirements,
            predicted_requirements,
            covered_expected_sources,
            covered_prediction_sources,
        ),
    )


def calculate_requirement_extraction_metrics(
    expected_requirements: list[ExpectedRequirement],
    predicted_requirements: list[JobRequirement],
    *,
    raw_job_text: str | None = None,
) -> RequirementExtractionMetrics:
    """Calculate atomic SCORE metrics; REVIEW_ONLY remains separate.

    Hallucination is unchanged: it is a conservative literal provenance check on unmatched
    parser ``source_text`` and does not establish semantic hallucination.
    """
    score_expected = [
        item for item in expected_requirements if item.label_decision is LabelDecision.SCORE
    ]
    review_expected = [
        item for item in expected_requirements if item.label_decision is LabelDecision.REVIEW_ONLY
    ]
    excluded_count = sum(
        item.label_decision is LabelDecision.EXCLUDE for item in expected_requirements
    )
    score_alignment = align_requirements(score_expected, predicted_requirements)
    review_alignment = align_requirements(review_expected, score_alignment.unmatched_predicted)
    true_positives = len(score_alignment.matches)
    precision = true_positives / len(predicted_requirements) if predicted_requirements else 0.0
    recall = true_positives / len(score_expected) if score_expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    category_accuracy = (
        sum(
            match.expected.category is match.predicted.category for match in score_alignment.matches
        )
        / true_positives
        if true_positives
        else 0.0
    )
    obligation_accuracy = (
        sum(
            match.expected.obligation is match.predicted.obligation
            for match in score_alignment.matches
        )
        / true_positives
        if true_positives
        else 0.0
    )
    hallucinated_count: int | None = None
    hallucinated_rate: float | None = None
    if raw_job_text is not None:
        normalized_job_text = _normalize_text(raw_job_text)
        hallucinated_count = sum(
            _normalize_text(item.source_text) not in normalized_job_text
            for item in score_alignment.unmatched_predicted
        )
        hallucinated_rate = (
            hallucinated_count / len(predicted_requirements) if predicted_requirements else 0.0
        )
    return RequirementExtractionMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        category_accuracy=category_accuracy,
        obligation_accuracy=obligation_accuracy,
        hallucinated_requirement_rate=hallucinated_rate,
        hallucinated_requirement_count=hallucinated_count,
        score_ground_truth_count=len(score_expected),
        review_only_ground_truth_count=len(review_expected),
        excluded_ground_truth_count=excluded_count,
        score_alignment=score_alignment,
        review_only_alignment=review_alignment,
    )
