from application_agent.domain.enums import RequirementCategory, RequirementObligation
from application_agent.domain.models import JobRequirement
from application_agent.matching.labeling import build_matching_labeling_template
from application_agent.retrieval.evaluation import (
    GroundTruthRequirementReference,
    RetrievalEvaluationCase,
    RetrievalEvaluationDataset,
)


def test_matching_export_preserves_retrieval_ground_truth_without_deriving_status() -> None:
    reference = GroundTruthRequirementReference(
        system_case_id="eval_job_001", requirement_label_id="gt_req_001"
    )
    requirement = JobRequirement(
        requirement_id="req-1",
        description="Python",
        normalized_name="python",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1,
        source_text="Python",
    )
    retrieval = RetrievalEvaluationDataset(
        evaluation_version="retrieval_v2",
        labeling_status="labeled",
        cases=[
            RetrievalEvaluationCase(
                case_id="ret17_001",
                ground_truth_requirement_ref=reference,
                requirement=requirement,
                relevant_evidence_ids=["A"],
            )
        ],
    )

    matching = build_matching_labeling_template(retrieval)

    assert matching.evaluation_version == "matching_v1"
    assert matching.labeling_status == "unlabeled"
    assert matching.cases[0].ground_truth_requirement_ref == reference
    assert matching.cases[0].requirement == requirement
    assert matching.cases[0].relevant_evidence_ids == ["A"]
    assert matching.cases[0].expected_match_status is None
