"""Create retriever-independent templates for manual retrieval labeling."""

from application_agent.domain.enums import RequirementCategory, RequirementObligation
from application_agent.domain.models import JobRequirement
from application_agent.evaluation.models import LabelDecision, SystemEvaluationCase
from application_agent.retrieval.evaluation import (
    GroundTruthRequirementReference,
    RetrievalEvaluationCase,
    RetrievalEvaluationDataset,
)

_IMPORTANCE_BY_OBLIGATION: dict[RequirementObligation, float] = {
    RequirementObligation.MUST: 1.0,
    RequirementObligation.STRONG_PREFERENCE: 0.75,
    RequirementObligation.PREFERENCE: 0.5,
    RequirementObligation.RESPONSIBILITY: 0.75,
    RequirementObligation.INFORMATIONAL: 0.25,
}


def build_phase17_labeling_template(
    system_cases: list[SystemEvaluationCase],
) -> RetrievalEvaluationDataset:
    """Export scored requirements without copying any existing retrieval labels."""
    retrieval_cases: list[RetrievalEvaluationCase] = []
    for system_case in system_cases:
        for expected in system_case.ground_truth.expected_requirements:
            if expected.label_decision is not LabelDecision.SCORE:
                continue
            obligation = (
                RequirementObligation.RESPONSIBILITY
                if expected.category is RequirementCategory.RESPONSIBILITY
                else expected.obligation
            )
            retrieval_cases.append(
                RetrievalEvaluationCase(
                    case_id=f"ret17_{len(retrieval_cases) + 1:03d}",
                    ground_truth_requirement_ref=GroundTruthRequirementReference(
                        system_case_id=system_case.case_id,
                        requirement_label_id=expected.label_id,
                    ),
                    requirement=JobRequirement(
                        requirement_id=f"{system_case.case_id}_{expected.label_id}",
                        description=expected.description,
                        normalized_name=expected.normalized_name,
                        category=expected.category,
                        obligation=obligation,
                        importance=_IMPORTANCE_BY_OBLIGATION[obligation],
                        source_text=expected.source_text,
                        required_years=expected.required_years,
                        mentioned_technologies=expected.mentioned_technologies,
                        constraints=expected.constraints,
                    ),
                    relevant_evidence_ids=[],
                    notes="Manual retrieval labeling required.",
                )
            )
    return RetrievalEvaluationDataset(
        evaluation_version="retrieval_v2",
        labeling_status="unlabeled",
        notes=(
            "Generated from Phase-17 requirement ground truth without consulting or copying "
            "retriever outputs or existing retrieval labels."
        ),
        cases=retrieval_cases,
    )
