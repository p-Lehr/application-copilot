from types import TracebackType
from typing import cast

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from application_agent.api.app import app
from application_agent.api.dependencies import get_database_engine


class FakeConnection:
    def __init__(self, *, fails: bool = False) -> None:
        self._fails = fails
        self.executed = False

    def __enter__(self) -> "FakeConnection":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None

    def execute(self, statement: object) -> None:
        self.executed = True
        if self._fails:
            raise SQLAlchemyError("database failed")


class FakeEngine:
    def __init__(self, *, fails: bool = False) -> None:
        self.connection = FakeConnection(fails=fails)

    def connect(self) -> FakeConnection:
        return self.connection


def test_ready_executes_database_check(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    engine = FakeEngine()
    app.dependency_overrides[get_database_engine] = lambda: cast(Engine, engine)

    with caplog.at_level("INFO"):
        response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}
    assert engine.connection.executed
    events = [record.msg for record in caplog.records if isinstance(record.msg, dict)]
    assert not any(
        event.get("http_path") == "/ready"
        and event.get("event") in {"http.request.started", "http.request.completed"}
        for event in events
    )


def test_ready_returns_503_when_database_check_fails(client: TestClient) -> None:
    engine = FakeEngine(fails=True)
    app.dependency_overrides[get_database_engine] = lambda: cast(Engine, engine)

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready"}
