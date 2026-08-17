from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from application_agent.api.app import app
from application_agent.api.dependencies import (
    get_analyze_job_use_case,
    get_candidate_profile,
)
from application_agent.errors import (
    InvalidStructuredOutputError,
    LLMProviderError,
    ModelUnavailableError,
    RejectedClaimError,
)


class FakeAnalyzeJobUseCase:
    def analyze(self, **_: Any) -> SimpleNamespace:
        return SimpleNamespace(
            job=SimpleNamespace(job_id="job_test"),
            fit_score=SimpleNamespace(total_score=82.5),
            recommendation=SimpleNamespace(value="APPLY"),
        )


class FailingAnalyzeJobUseCase:
    def __init__(self, error: Exception) -> None:
        self._error = error

    def analyze(self, **_: Any) -> None:
        raise self._error


def override_use_case() -> FakeAnalyzeJobUseCase:
    return FakeAnalyzeJobUseCase()


def override_profile() -> object:
    return object()


def test_create_analysis_returns_summary(client: TestClient) -> None:
    app.dependency_overrides[get_analyze_job_use_case] = override_use_case
    app.dependency_overrides[get_candidate_profile] = override_profile

    response = client.post(
        "/api/v1/analyses",
        json={
            "job_id": "job_test",
            "job_text": "We are looking for a Machine Learning Engineer.",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "job_id": "job_test",
        "total_score": 82.5,
        "recommendation": "APPLY",
    }


def test_create_analysis_rejects_missing_job_text(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/v1/analyses",
        json={
            "job_id": "job_test",
        },
    )

    assert response.status_code == 422


def test_create_analysis_rejects_empty_job_text(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/v1/analyses",
        json={
            "job_id": "job_test",
            "job_text": "",
        },
    )

    assert response.status_code == 422


def test_create_analysis_rejects_empty_job_id(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/v1/analyses",
        json={
            "job_id": "",
            "job_text": "Machine Learning Engineer",
        },
    )

    assert response.status_code == 422


def test_analysis_maps_model_unavailable_to_503(
    client: TestClient,
) -> None:
    def failing_use_case() -> FailingAnalyzeJobUseCase:
        return FailingAnalyzeJobUseCase(ModelUnavailableError("internal test detail"))

    app.dependency_overrides[get_analyze_job_use_case] = failing_use_case
    app.dependency_overrides[get_candidate_profile] = override_profile

    response = client.post(
        "/api/v1/analyses",
        json={
            "job_id": "job_test",
            "job_text": "Machine Learning Engineer",
        },
    )

    assert response.status_code == 503
    assert response.json() == {
        "code": "model_unavailable",
        "message": "The LLM service is currently unavailable.",
    }
    assert "internal test detail" not in response.text


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_code"),
    [
        (
            InvalidStructuredOutputError("private model detail"),
            502,
            "invalid_model_output",
        ),
        (
            LLMProviderError("private provider detail"),
            502,
            "llm_provider_error",
        ),
        (
            RejectedClaimError("private claim detail"),
            500,
            "analysis_failed",
        ),
    ],
)
def test_analysis_maps_internal_errors_to_safe_http_responses(
    client: TestClient,
    error: Exception,
    expected_status: int,
    expected_code: str,
) -> None:
    def failing_use_case() -> FailingAnalyzeJobUseCase:
        return FailingAnalyzeJobUseCase(error)

    app.dependency_overrides[get_analyze_job_use_case] = failing_use_case
    app.dependency_overrides[get_candidate_profile] = override_profile

    response = client.post(
        "/api/v1/analyses",
        json={
            "job_id": "job_test",
            "job_text": "Machine Learning Engineer",
        },
    )

    assert response.status_code == expected_status
    assert response.json()["code"] == expected_code
    assert "private" not in response.text
