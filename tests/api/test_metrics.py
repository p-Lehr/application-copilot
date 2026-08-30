from fastapi.testclient import TestClient
from prometheus_client import CONTENT_TYPE_LATEST


def test_metrics_exposes_default_registry_without_sensitive_ids(client: TestClient) -> None:
    response = client.get("/metrics", headers={"X-Request-ID": "must-not-be-exposed"})

    assert response.status_code == 200
    assert response.headers["content-type"] == CONTENT_TYPE_LATEST
    assert "application_analysis_total" in response.text
    assert "application_llm_requests_total" in response.text
    assert "application_embedding_requests_total" in response.text
    assert "application_retrieval_requests_total" in response.text
    assert "application_persistence_operations_total" in response.text
    assert "application_agent_runs_total" in response.text
    assert "application_agent_tool_calls_total" in response.text
    assert "application_agent_run_duration_seconds" in response.text
    assert "must-not-be-exposed" not in response.text
    for forbidden_label in (
        "request_id=",
        "analysis_id=",
        "job_id=",
        "requirement_id=",
        "profile_id=",
    ):
        assert forbidden_label not in response.text
