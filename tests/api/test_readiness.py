from fastapi.testclient import TestClient

from application_agent.api.app import app
from application_agent.api.dependencies import check_readiness


def test_ready_returns_ready(client: TestClient) -> None:
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_ready_returns_503_when_dependency_is_not_ready(
    client: TestClient,
) -> None:
    def override_readiness() -> bool:
        return False

    app.dependency_overrides[check_readiness] = override_readiness

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready"}
