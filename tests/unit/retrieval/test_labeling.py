from application_agent.evaluation.models import SystemEvaluationCase
from application_agent.retrieval.labeling import build_phase17_labeling_template


def _system_case() -> SystemEvaluationCase:
    source_text = "Python knowledge is required."
    return SystemEvaluationCase.model_validate(
        {
            "schema_version": "1.1",
            "case_id": "eval_job_001",
            "fit_bucket": "GOOD",
            "language": "en",
            "expected_title": "Developer",
            "source_name": "Fixture",
            "raw_job_text": source_text,
            "ground_truth": {
                "expected_requirements": [
                    {
                        "label_id": "gt_req_001",
                        "description": "Python knowledge",
                        "normalized_name": "Python",
                        "source_text": source_text,
                        "category": "TECHNOLOGY",
                        "obligation": "MUST",
                        "mentioned_technologies": ["Python"],
                        "retrieval_relevant_evidence_ids": ["must_not_be_copied"],
                        "match_supporting_evidence_ids": ["must_not_be_copied"],
                        "expected_match_status": "VERIFIED",
                        "label_decision": "SCORE",
                    }
                ],
                "expected_recommendation": "APPLY",
            },
        }
    )


def test_labeling_template_exports_requirements_without_retrieval_labels() -> None:
    dataset = build_phase17_labeling_template([_system_case()])

    assert dataset.evaluation_version == "retrieval_v2"
    assert dataset.labeling_status == "unlabeled"
    assert len(dataset.cases) == 1
    case = dataset.cases[0]
    assert case.case_id == "ret17_001"
    assert case.ground_truth_requirement_ref is not None
    assert case.ground_truth_requirement_ref.system_case_id == "eval_job_001"
    assert case.ground_truth_requirement_ref.requirement_label_id == "gt_req_001"
    assert case.requirement.normalized_name == "Python"
    assert case.relevant_evidence_ids == []
