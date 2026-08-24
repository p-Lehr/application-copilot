from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from application_agent.api.app import app
from application_agent.api.dependencies import (
    get_analysis_repository,
    get_analyze_and_persist_use_case,
    get_candidate_profile,
)
from application_agent.domain.enums import Recommendation, VerificationStatus
from application_agent.domain.models import FitScore, RequirementMatch, StoredAnalysis
from application_agent.errors import (
    DatabaseUnavailableError,
    InvalidStructuredOutputError,
    LLMProviderError,
    ModelUnavailableError,
    PersistenceError,
    RejectedClaimError,
)


class FakeAnalyzeJobUseCase:
    def analyze(self, **_: Any) -> SimpleNamespace:
        return SimpleNamespace(
            analysis_id="analysis_test",
            report=SimpleNamespace(
                job=SimpleNamespace(job_id="job_test"),
                fit_score=SimpleNamespace(total_score=82.5),
                recommendation=SimpleNamespace(value="APPLY"),
            ),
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
    app.dependency_overrides[get_analyze_and_persist_use_case] = override_use_case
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
        "analysis_id": "analysis_test",
        "job_id": "job_test",
        "total_score": 82.5,
        "recommendation": "APPLY",
    }


def test_create_analysis_rejects_missing_job_text(
    client: TestClient,
) -> None:
    app.dependency_overrides[get_analyze_and_persist_use_case] = override_use_case
    app.dependency_overrides[get_candidate_profile] = override_profile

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
    app.dependency_overrides[get_analyze_and_persist_use_case] = override_use_case
    app.dependency_overrides[get_candidate_profile] = override_profile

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
    app.dependency_overrides[get_analyze_and_persist_use_case] = override_use_case
    app.dependency_overrides[get_candidate_profile] = override_profile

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

    app.dependency_overrides[get_analyze_and_persist_use_case] = failing_use_case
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
        (
            PersistenceError("private persistence detail"),
            500,
            "persistence_error",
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

    app.dependency_overrides[get_analyze_and_persist_use_case] = failing_use_case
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


class FakeAnalysisRepository:
    def __init__(self, analysis: StoredAnalysis | None) -> None:
        self._analysis = analysis

    def get_by_analysis_id(self, analysis_id: str) -> StoredAnalysis | None:
        if self._analysis is not None and self._analysis.analysis_id == analysis_id:
            return self._analysis
        return None


def stored_analysis() -> StoredAnalysis:
    return StoredAnalysis(
        analysis_id="analysis_test",
        job_id="job_test",
        profile_id="profile_test",
        recommendation=Recommendation.APPLY,
        fit_score=FitScore(
            total_score=82.5,
            technical_score=80,
            experience_score=81,
            responsibility_score=82,
            preference_score=83,
            constraint_score=84,
        ),
        matches=[
            RequirementMatch(
                requirement_id="req-1",
                status=VerificationStatus.VERIFIED,
                evidence_ids=["ev-1"],
                confidence=0.9,
                explanation="Direct evidence",
            )
        ],
        created_at=datetime(2026, 8, 19, tzinfo=UTC),
    )


def test_get_analysis_returns_explicit_response(client: TestClient) -> None:
    app.dependency_overrides[get_analysis_repository] = lambda: FakeAnalysisRepository(
        stored_analysis()
    )
    response = client.get("/api/v1/analyses/analysis_test")

    assert response.status_code == 200
    assert response.json()["analysis_id"] == "analysis_test"
    assert response.json()["matches"] == [
        {
            "requirement_id": "req-1",
            "status": "VERIFIED",
            "evidence_ids": ["ev-1"],
            "confidence": 0.9,
            "human_review_required": False,
        }
    ]


def test_get_unknown_analysis_returns_404(client: TestClient) -> None:
    app.dependency_overrides[get_analysis_repository] = lambda: FakeAnalysisRepository(None)
    response = client.get("/api/v1/analyses/missing")

    assert response.status_code == 404
    assert response.json()["code"] == "resource_not_found"


def test_database_unavailable_returns_safe_503(client: TestClient) -> None:
    def unavailable() -> FailingAnalyzeJobUseCase:
        return FailingAnalyzeJobUseCase(DatabaseUnavailableError("secret connection detail"))

    app.dependency_overrides[get_analyze_and_persist_use_case] = unavailable
    app.dependency_overrides[get_candidate_profile] = override_profile
    response = client.post(
        "/api/v1/analyses",
        json={"job_id": "job_test", "job_text": "Machine Learning Engineer"},
    )

    assert response.status_code == 503
    assert response.json()["code"] == "database_unavailable"
    assert "secret" not in response.text
