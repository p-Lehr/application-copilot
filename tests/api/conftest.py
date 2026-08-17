from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from application_agent.api.app import app


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    app.dependency_overrides.clear()

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
