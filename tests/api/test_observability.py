from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

import pytest
from fastapi.testclient import TestClient


def test_request_id_is_generated_and_returned(client: TestClient) -> None:
    response = client.get("/health")

    assert str(UUID(response.headers["x-request-id"])) == response.headers["x-request-id"]


def test_valid_request_id_is_propagated(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "client-request_42"})

    assert response.headers["x-request-id"] == "client-request_42"


def test_invalid_request_id_is_replaced(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "invalid request id"})

    assert response.headers["x-request-id"] != "invalid request id"
    UUID(response.headers["x-request-id"])


def test_request_context_is_isolated_between_requests(client: TestClient) -> None:
    request_ids = ["parallel-one", "parallel-two"]

    def request(request_id: str) -> str:
        response = client.get("/health", headers={"X-Request-ID": request_id})
        return str(response.headers["x-request-id"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        returned = list(pool.map(request, request_ids))

    assert returned == request_ids


def test_structured_request_events_have_required_fields(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO"):
        response = client.get(
            "/api/v1/not-present",
            headers={"X-Request-ID": "structured-test"},
        )
    events = [record.msg for record in caplog.records if isinstance(record.msg, dict)]

    completed = next(event for event in events if event.get("event") == "http.request.completed")
    assert completed["request_id"] == "structured-test"
    assert completed["http_method"] == "GET"
    assert completed["http_path"] == "/api/v1/not-present"
    assert completed["http_status_code"] == response.status_code
    assert completed["level"] == "info"
    assert isinstance(completed["duration_ms"], int | float)
    assert completed["duration_ms"] >= 0
    assert "timestamp" in completed


def test_sensitive_request_content_is_not_logged(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
    isolated_analysis_dependencies: None,
) -> None:
    secret_job_text = "TOP-SECRET candidate job body"
    with caplog.at_level("INFO"):
        response = client.post(
            "/api/v1/analyses",
            headers={"X-Request-ID": "sensitive-test"},
            json={"job_id": "", "job_text": secret_job_text, "secret": "hidden"},
        )
    captured = " ".join(str(record.msg) for record in caplog.records)

    assert response.status_code == 422
    assert secret_job_text not in captured
    assert "hidden" not in captured


@pytest.mark.parametrize("path", ["/health", "/metrics"])
def test_successful_operational_polling_has_no_normal_http_info_log(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
    path: str,
) -> None:
    with caplog.at_level("INFO"):
        response = client.get(path)

    assert response.status_code == 200
    events = [record.msg for record in caplog.records if isinstance(record.msg, dict)]
    assert not any(
        event.get("http_path") == path
        and event.get("event") in {"http.request.started", "http.request.completed"}
        for event in events
    )
