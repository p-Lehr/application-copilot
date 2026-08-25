import pytest
from pydantic import ValidationError

from application_agent.domain.enums import (
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import JobRequirement
from application_agent.evaluation import (
    ATOMIC_CONTENT_THRESHOLD,
    DIRECTIONAL_COVERAGE_THRESHOLD,
    TOKEN_OVERLAP_THRESHOLD,
    ExpectedRequirement,
    LabelDecision,
    RequirementMatchKind,
    align_requirements,
    calculate_requirement_extraction_metrics,
)
from application_agent.evaluation.requirement_extraction import (
    _directional_expected_coverage,
)


def _expected(
    label_id: str,
    source_text: str,
    *,
    category: RequirementCategory = RequirementCategory.TECHNOLOGY,
    obligation: RequirementObligation = RequirementObligation.MUST,
    label_decision: LabelDecision = LabelDecision.SCORE,
    alignment_text: str | None = None,
) -> ExpectedRequirement:
    return ExpectedRequirement(
        label_id=label_id,
        description=source_text,
        normalized_name=source_text,
        source_text=source_text,
        alignment_text=alignment_text or source_text,
        category=category,
        obligation=obligation,
        expected_match_status=VerificationStatus.VERIFIED,
        label_decision=label_decision,
    )


def _predicted(
    requirement_id: str,
    source_text: str,
    *,
    category: RequirementCategory = RequirementCategory.TECHNOLOGY,
    obligation: RequirementObligation = RequirementObligation.MUST,
    description: str | None = None,
    normalized_name: str | None = None,
) -> JobRequirement:
    return JobRequirement(
        requirement_id=requirement_id,
        description=description or source_text,
        normalized_name=normalized_name or description or source_text,
        source_text=source_text,
        category=category,
        obligation=obligation,
        importance=1.0,
    )


def test_alignment_prioritizes_normalized_exact_and_containment_matches() -> None:
    expected = [
        _expected("gt_req_001", "Python and SQL experience"),
        _expected("gt_req_002", "Cloud deployment"),
    ]
    predicted = [
        _predicted("req_001", "  PYTHON   AND sql EXPERIENCE "),
        _predicted("req_002", "Hands-on Cloud deployment in production"),
    ]

    result = align_requirements(expected, predicted)

    assert [match.match_kind for match in result.matches] == [
        RequirementMatchKind.EXACT,
        RequirementMatchKind.CONTAINMENT,
    ]
    assert not result.unmatched_expected
    assert not result.unmatched_predicted


def test_alignment_uses_documented_token_overlap_threshold() -> None:
    # Five of seven union tokens overlap, safely above the public 0.6 threshold.
    assert TOKEN_OVERLAP_THRESHOLD == 0.6
    assert ATOMIC_CONTENT_THRESHOLD == 0.6
    expected = [_expected("gt_req_001", "Python APIs for cloud data pipelines")]
    predicted = [_predicted("req_001", "Python APIs and cloud data pipelines")]

    result = align_requirements(expected, predicted)

    assert result.matches[0].match_kind is RequirementMatchKind.TOKEN_OVERLAP
    assert result.matches[0].score == pytest.approx(5 / 7)


def test_alignment_rejects_token_overlap_below_threshold() -> None:
    result = align_requirements(
        [_expected("gt_req_001", "Python APIs and data pipelines")],
        [_predicted("req_001", "Python services for web applications")],
    )

    assert not result.matches


def test_alignment_is_one_to_one_and_deterministic_for_duplicate_predictions() -> None:
    expected = [_expected("gt_req_001", "Python experience")]
    predicted = [
        _predicted("req_001", "Python experience"),
        _predicted("req_002", "Python experience"),
    ]

    result = align_requirements(expected, predicted)

    assert result.matches[0].predicted.requirement_id == "req_001"
    assert [item.requirement_id for item in result.unmatched_predicted] == ["req_002"]


def test_metrics_cover_detection_labels_and_hallucinations() -> None:
    expected = [
        _expected("gt_req_001", "Python experience"),
        _expected(
            "gt_req_002",
            "Lead workshops",
            category=RequirementCategory.RESPONSIBILITY,
            obligation=RequirementObligation.RESPONSIBILITY,
        ),
        _expected("gt_req_003", "AWS experience"),
    ]
    predicted = [
        _predicted("req_001", "Python experience"),
        _predicted(
            "req_002",
            "Lead workshops",
            category=RequirementCategory.SOFT_SKILL,
            obligation=RequirementObligation.RESPONSIBILITY,
        ),
        _predicted("req_003", "Unrelated office management requirement"),
    ]

    metrics = calculate_requirement_extraction_metrics(
        expected,
        predicted,
        raw_job_text=(
            "Python experience. Lead workshops. AWS experience. "
            "Unrelated office management requirement."
        ),
    )

    assert metrics.precision == pytest.approx(2 / 3)
    assert metrics.recall == pytest.approx(2 / 3)
    assert metrics.f1 == pytest.approx(2 / 3)
    assert metrics.category_accuracy == 0.5
    assert metrics.obligation_accuracy == 1.0
    assert metrics.hallucinated_requirement_rate == 0.0


def test_empty_inputs_produce_defined_zero_metrics() -> None:
    metrics = calculate_requirement_extraction_metrics([], [])

    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1 == 0.0
    assert metrics.category_accuracy == 0.0
    assert metrics.obligation_accuracy == 0.0
    assert metrics.hallucinated_requirement_rate is None


def test_review_only_does_not_affect_recall_and_is_reported_separately() -> None:
    expected = [
        _expected("gt_req_001", "Python experience"),
        _expected(
            "gt_req_002",
            "Optional workshop experience",
            label_decision=LabelDecision.REVIEW_ONLY,
        ),
    ]

    metrics = calculate_requirement_extraction_metrics(
        expected,
        [_predicted("req_001", "Python experience")],
    )

    assert metrics.recall == 1.0
    assert metrics.review_only_ground_truth_count == 1
    assert not metrics.review_only_alignment.matches
    assert [item.label_id for item in metrics.review_only_alignment.unmatched_expected] == [
        "gt_req_002"
    ]


def test_exclude_does_not_affect_recall_or_review_alignment() -> None:
    expected = [
        _expected("gt_req_001", "Python experience"),
        _expected(
            "gt_req_002",
            "Employer marketing statement",
            label_decision=LabelDecision.EXCLUDE,
        ),
    ]

    metrics = calculate_requirement_extraction_metrics(
        expected,
        [_predicted("req_001", "Python experience")],
    )

    assert metrics.recall == 1.0
    assert metrics.excluded_ground_truth_count == 1
    assert metrics.review_only_ground_truth_count == 0


def test_unmatched_score_requirement_reduces_recall() -> None:
    expected = [
        _expected("gt_req_001", "Python experience"),
        _expected("gt_req_002", "AWS experience"),
    ]

    metrics = calculate_requirement_extraction_metrics(
        expected,
        [_predicted("req_001", "Python experience")],
    )

    assert metrics.recall == 0.5
    assert metrics.score_ground_truth_count == 2


def test_prediction_aligned_to_review_only_is_not_a_score_true_positive() -> None:
    expected = [
        _expected(
            "gt_req_001",
            "Optional workshop experience",
            label_decision=LabelDecision.REVIEW_ONLY,
        )
    ]
    predicted = [_predicted("req_001", "Optional workshop experience")]

    metrics = calculate_requirement_extraction_metrics(expected, predicted)

    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.score_ground_truth_count == 0
    assert metrics.review_only_alignment.matches[0].predicted.requirement_id == "req_001"


def test_empty_score_ground_truth_has_zero_main_metrics() -> None:
    metrics = calculate_requirement_extraction_metrics(
        [
            _expected(
                "gt_req_001",
                "Review this requirement",
                label_decision=LabelDecision.REVIEW_ONLY,
            ),
            _expected(
                "gt_req_002",
                "Ignore this statement",
                label_decision=LabelDecision.EXCLUDE,
            ),
        ],
        [_predicted("req_001", "Review this requirement")],
    )

    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1 == 0.0
    assert metrics.category_accuracy == 0.0
    assert metrics.obligation_accuracy == 0.0


def test_hallucination_requires_missing_deterministic_source_support() -> None:
    predicted = [
        _predicted("req_001", "A statement present in the job text"),
        _predicted("req_002", "A statement invented by the parser"),
    ]

    metrics = calculate_requirement_extraction_metrics(
        [],
        predicted,
        raw_job_text="Opening.  A STATEMENT present   in the job text. Closing.",
    )

    assert metrics.precision == 0.0
    assert metrics.hallucinated_requirement_rate == 0.5


def test_shared_source_matches_only_semantically_compatible_atomic_requirement() -> None:
    source = "Python, Kubernetes and stakeholder communication are required."
    expected = [
        _expected("gt_req_001", source, alignment_text="Python"),
        _expected("gt_req_002", source, alignment_text="Kubernetes"),
        _expected("gt_req_003", source, alignment_text="stakeholder communication"),
    ]
    predicted = [
        _predicted("req_001", source, description="Python"),
        _predicted("req_002", source, description="Budget planning"),
        _predicted("req_003", source, description="Office administration"),
    ]

    result = align_requirements(expected, predicted)

    aligned_ids = [
        (match.expected.label_id, match.predicted.requirement_id) for match in result.matches
    ]
    assert aligned_ids == [("gt_req_001", "req_001")]
    assert result.source_coverage.source_recall == 1.0
    assert result.source_coverage.covered_ground_truth_source_count == 1


def test_atomic_character_similarity_accepts_analytical_skills_inflection() -> None:
    source = "Gesucht sind starke analytische Skills."
    result = align_requirements(
        [_expected("gt_req_001", source, alignment_text="starke analytische Skills")],
        [_predicted("req_001", source, description="Darstellung analytischer Skills")],
    )

    assert len(result.matches) == 1
    assert result.matches[0].match_kind is RequirementMatchKind.TOKEN_PREFIX_OVERLAP


def test_atomic_similarity_rejects_unrelated_experimentation_content() -> None:
    source = "Wir suchen starke analytische Skills und Spaß daran, Neues auszuprobieren."
    result = align_requirements(
        [_expected("gt_req_001", source, alignment_text="Spaß daran, Neues auszuprobieren")],
        [_predicted("req_001", source, description="Darstellung analytischer Skills")],
    )

    assert not result.matches


def test_combined_prediction_can_match_at_most_one_atomic_requirement() -> None:
    source = "Python and SQL are required."
    result = align_requirements(
        [
            _expected("gt_req_001", source, alignment_text="Python"),
            _expected("gt_req_002", source, alignment_text="SQL"),
        ],
        [_predicted("req_001", source, description="Python and SQL")],
    )

    assert len(result.matches) == 1
    assert len(result.unmatched_expected) == 1


def test_maximum_weight_matching_beats_greedy_assignment() -> None:
    source = "Python APIs and cloud data pipelines."
    expected = [
        _expected("gt_req_001", source, alignment_text="Python APIs"),
        _expected("gt_req_002", source, alignment_text="cloud data pipelines"),
    ]
    predicted = [
        _predicted("req_001", source, description="Python APIs cloud data pipelines"),
        _predicted("req_002", source, description="Python APIs"),
    ]

    result = align_requirements(expected, predicted)

    aligned_ids = [
        (match.expected.label_id, match.predicted.requirement_id) for match in result.matches
    ]
    assert aligned_ids == [
        ("gt_req_001", "req_002"),
        ("gt_req_002", "req_001"),
    ]


def test_category_and_obligation_are_evaluated_only_after_content_alignment() -> None:
    source = "Python is required."
    metrics = calculate_requirement_extraction_metrics(
        [
            _expected(
                "gt_req_001",
                source,
                category=RequirementCategory.TECHNOLOGY,
                obligation=RequirementObligation.MUST,
                alignment_text="Python",
            )
        ],
        [
            _predicted(
                "req_001",
                source,
                category=RequirementCategory.RESPONSIBILITY,
                obligation=RequirementObligation.RESPONSIBILITY,
                description="Python",
            )
        ],
    )

    assert metrics.recall == 1.0
    assert metrics.category_accuracy == 0.0
    assert metrics.obligation_accuracy == 0.0


def test_alignment_text_must_occur_in_source_text() -> None:
    with pytest.raises(ValidationError, match="alignment_text must occur in source_text"):
        _expected(
            "gt_req_001",
            "Python is required.",
            alignment_text="Kubernetes",
        )


def test_directional_coverage_matches_long_under_atomized_llm_prediction() -> None:
    assert DIRECTIONAL_COVERAGE_THRESHOLD == 0.75
    source = (
        "Take over and maintain the existing LLM pipelines: assess the current architecture, "
        "identify failure modes, prioritise fixes, and refactor and extend without disrupting "
        "production"
    )
    prediction = (
        "Take over and maintain existing LLM pipelines by assessing architecture, identifying "
        "failure modes and prioritizing fixes"
    )
    result = align_requirements(
        [
            _expected(
                "gt_req_001",
                source,
                alignment_text="Take over and maintain the existing LLM pipelines",
            )
        ],
        [_predicted("req_001", source, description=prediction)],
    )

    assert len(result.matches) == 1
    assert result.matches[0].match_kind is RequirementMatchKind.DIRECTIONAL_COVERAGE


def test_directional_coverage_handles_inflection_inside_long_prediction() -> None:
    source = "Assess the architecture, identify failure modes, and prioritise fixes."
    result = align_requirements(
        [_expected("gt_req_001", source, alignment_text="identify failure modes")],
        [
            _predicted(
                "req_001",
                source,
                description=(
                    "Assessing architecture, identifying failure modes and prioritizing fixes"
                ),
            )
        ],
    )

    assert len(result.matches) == 1
    assert result.matches[0].match_kind is RequirementMatchKind.DIRECTIONAL_COVERAGE


def test_directional_coverage_handles_german_nominalization() -> None:
    source = (
        "Du repräsentierst die Cologne Intelligence bei unseren Kunden, zeigst die Potenziale "
        "von Data Science und KI auf und begleitest den Weg bis zum Deployment."
    )
    result = align_requirements(
        [
            _expected(
                "gt_req_001",
                source,
                alignment_text="repräsentierst die Cologne Intelligence bei unseren Kunden",
            )
        ],
        [
            _predicted(
                "req_001",
                source,
                description=(
                    "Repräsentation der Cologne Intelligence bei Kunden, Darstellung von Data "
                    "Science- und KI-Potenzialen"
                ),
            )
        ],
    )

    assert len(result.matches) == 1
    assert result.matches[0].match_kind is RequirementMatchKind.DIRECTIONAL_COVERAGE


def test_combined_prediction_matches_exactly_one_of_three_covered_atoms() -> None:
    source = (
        "Du repräsentierst die Cologne Intelligence bei unseren Kunden, zeigst die Potenziale "
        "von Data Science und KI auf und begleitest den Weg von der Fragestellung bis zum "
        "Deployment."
    )
    expected = [
        _expected(
            "gt_req_001",
            source,
            alignment_text="repräsentierst die Cologne Intelligence bei unseren Kunden",
        ),
        _expected(
            "gt_req_002",
            source,
            alignment_text="Potenziale von Data Science und KI",
        ),
        _expected(
            "gt_req_003",
            source,
            alignment_text="von der Fragestellung bis zum Deployment",
        ),
    ]
    prediction = _predicted(
        "req_001",
        source,
        description=(
            "Repräsentation der Cologne Intelligence bei Kunden, Darstellung von Data Science- "
            "und KI-Potenzialen sowie Begleitung des Weges von der Fragestellung bis zum "
            "Deployment"
        ),
    )

    result = align_requirements(expected, [prediction])

    assert len(result.matches) == 1
    assert len(result.unmatched_expected) == 2
    assert not result.unmatched_predicted


@pytest.mark.parametrize(
    ("alignment_text", "prediction"),
    [
        (
            "starke analytische Skills",
            "Verstärkung des Data Science & AI-Teams in Köln",
        ),
        (
            "Spaß daran, Neues auszuprobieren",
            "Darstellung analytischer Skills",
        ),
    ],
)
def test_directional_coverage_does_not_restore_known_false_matches(
    alignment_text: str,
    prediction: str,
) -> None:
    source = f"Gesucht werden {alignment_text}."
    result = align_requirements(
        [_expected("gt_req_001", source, alignment_text=alignment_text)],
        [_predicted("req_001", source, description=prediction)],
    )

    assert not result.matches


def test_directional_coverage_is_disabled_for_generic_single_token() -> None:
    assert _directional_expected_coverage("Build", "Building unrelated things") is None
    source = "Build and operate automated workflows."
    result = align_requirements(
        [_expected("gt_req_001", source, alignment_text="Build")],
        [_predicted("req_001", source, description="Building unrelated presentation slides")],
    )

    assert result.matches[0].match_kind is RequirementMatchKind.CONTAINMENT


def test_directional_alignment_does_not_use_category_or_obligation() -> None:
    source = "Identify failure modes and prioritise fixes."
    metrics = calculate_requirement_extraction_metrics(
        [
            _expected(
                "gt_req_001",
                source,
                alignment_text="identify failure modes",
                category=RequirementCategory.TECHNOLOGY,
                obligation=RequirementObligation.MUST,
            )
        ],
        [
            _predicted(
                "req_001",
                source,
                description="Identifying failure modes while assessing architecture",
                category=RequirementCategory.RESPONSIBILITY,
                obligation=RequirementObligation.RESPONSIBILITY,
            )
        ],
    )

    assert metrics.recall == 1.0
    assert metrics.category_accuracy == 0.0
    assert metrics.obligation_accuracy == 0.0


def test_generic_requirement_tokens_cannot_match_distinct_container_content() -> None:
    source = "Erfahrung mit Containerisierung und Kubernetes."
    result = align_requirements(
        [
            _expected(
                "gt_req_001",
                source,
                alignment_text="Erfahrung mit Containerisierung",
            )
        ],
        [_predicted("req_001", source, description="Erfahrung mit Kubernetes")],
    )

    assert not result.matches


def test_distinctive_kubernetes_token_preserves_atomic_match() -> None:
    source = "Erfahrung mit Containerisierung und mit Kubernetes gearbeitet."
    result = align_requirements(
        [
            _expected(
                "gt_req_001",
                source,
                alignment_text="mit Kubernetes gearbeitet",
            )
        ],
        [_predicted("req_001", source, description="Erfahrung mit Kubernetes")],
    )

    assert len(result.matches) == 1
    assert result.matches[0].match_kind is RequirementMatchKind.TOKEN_PREFIX_OVERLAP


def test_cloud_group_never_aligns_containerization_to_kubernetes() -> None:
    source = (
        "Cloud oder On-Premise? Im Umgang mit Azure oder AWS bist du vertraut und hast "
        "Erfahrung mit Containerisierung. Wenn du bereits mit Kubernetes gearbeitet hast, "
        "umso besser!"
    )
    expected = [
        _expected("gt_req_001", source, alignment_text="Azure oder AWS"),
        _expected(
            "gt_req_002",
            source,
            alignment_text="Erfahrung mit Containerisierung",
        ),
        _expected(
            "gt_req_003",
            source,
            alignment_text="mit Kubernetes gearbeitet",
        ),
    ]
    predictions = [
        _predicted(
            "req_001",
            source,
            description="Cloud-Erfahrung mit Azure oder AWS und Containerisierung",
        ),
        _predicted("req_002", source, description="Erfahrung mit Kubernetes"),
    ]

    result = align_requirements(expected, predictions)

    pairs = {(match.expected.label_id, match.predicted.requirement_id) for match in result.matches}
    assert pairs == {("gt_req_002", "req_001"), ("gt_req_003", "req_002")}
    assert [item.label_id for item in result.unmatched_expected] == ["gt_req_001"]
    assert not result.unmatched_predicted
