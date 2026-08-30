from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from application_agent.api.app import app
from application_agent.api.dependencies import (
    get_analyze_and_persist_use_case,
    get_candidate_profile,
)


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    app.dependency_overrides.clear()

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
def isolated_analysis_dependencies(client: TestClient) -> None:
    app.dependency_overrides[get_analyze_and_persist_use_case] = object
    app.dependency_overrides[get_candidate_profile] = object
