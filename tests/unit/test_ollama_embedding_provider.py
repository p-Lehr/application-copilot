from typing import Any

import pytest
import requests
from prometheus_client import REGISTRY

from application_agent.adapters.embedding.ollama_provider import OllamaEmbeddingProvider
from application_agent.config import Settings
from application_agent.errors import (
    EmbeddingModelUnavailableError,
    EmbeddingTimeoutError,
    InvalidEmbeddingOutputError,
)
from application_agent.ports.embedding_provider import EmbeddingProvider


class FakeResponse:
    def __init__(self, data: object, status_code: int = 200) -> None:
        self._data = data
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            response = requests.Response()
            response.status_code = self.status_code
            raise requests.exceptions.HTTPError(response=response)

    def json(self) -> object:
        return self._data


def _provider(*, retries: int = 0) -> OllamaEmbeddingProvider:
    return OllamaEmbeddingProvider(
        Settings(
            ollama_base_url="http://test-ollama:11434/",
            ollama_embedding_model="test-embedding-model",
            ollama_connect_timeout=1.0,
            ollama_read_timeout=2.0,
            ollama_max_retries=retries,
        )
    )


def test_provider_satisfies_port() -> None:
    provider: EmbeddingProvider = _provider()
    assert provider is not None


def test_embed_returns_one_1024_dimensional_float_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_post(
        url: str,
        *,
        json: Any,
        timeout: tuple[float, float],
    ) -> FakeResponse:
        captured.update(url=url, json=json, timeout=timeout)
        return FakeResponse({"embeddings": [[index for index in range(1024)]]})

    monkeypatch.setattr(requests, "post", fake_post)

    result = _provider().embed("AWS Glue data pipeline optimization")

    assert result == [float(index) for index in range(1024)]
    assert captured == {
        "url": "http://test-ollama:11434/api/embed",
        "json": {
            "model": "test-embedding-model",
            "input": "AWS Glue data pipeline optimization",
        },
        "timeout": (1.0, 2.0),
    }


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_input_is_rejected_without_http_call(
    monkeypatch: pytest.MonkeyPatch,
    text: str,
) -> None:
    def unexpected_post(*args: object, **kwargs: object) -> FakeResponse:
        pytest.fail("HTTP must not be called for empty input")

    monkeypatch.setattr(requests, "post", unexpected_post)

    with pytest.raises(ValueError, match="must not be empty"):
        _provider().embed(text)


@pytest.mark.parametrize(
    "response_data",
    [
        {},
        {"embeddings": []},
        {"embeddings": [[0.0] * 1024, [1.0] * 1024]},
        {"embeddings": [["not-numeric"] * 1024]},
        {"embeddings": [[0.0] * 768]},
    ],
    ids=["missing", "empty", "multiple", "non-numeric", "wrong-dimension"],
)
def test_invalid_response_is_mapped(
    monkeypatch: pytest.MonkeyPatch,
    response_data: object,
) -> None:
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: FakeResponse(response_data),
    )

    with pytest.raises(InvalidEmbeddingOutputError):
        _provider().embed("valid input")


@pytest.mark.parametrize(
    ("source_error", "expected_error"),
    [
        (requests.exceptions.Timeout("slow"), EmbeddingTimeoutError),
        (requests.exceptions.ConnectionError("offline"), EmbeddingModelUnavailableError),
    ],
)
def test_transport_errors_are_mapped(
    monkeypatch: pytest.MonkeyPatch,
    source_error: requests.exceptions.RequestException,
    expected_error: type[Exception],
) -> None:
    def fake_post(*args: object, **kwargs: object) -> FakeResponse:
        raise source_error

    monkeypatch.setattr(requests, "post", fake_post)

    with pytest.raises(expected_error) as error_info:
        _provider().embed("private evidence text")

    assert error_info.value.__cause__ is source_error
    assert "private evidence text" not in str(error_info.value)


@pytest.mark.parametrize("status_code", [400, 429, 500])
def test_http_errors_are_abstracted(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: FakeResponse({}, status_code=status_code),
    )

    with pytest.raises(EmbeddingModelUnavailableError):
        _provider().embed("valid input")


def test_retry_succeeds_after_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    call_count = 0

    def fake_post(*args: object, **kwargs: object) -> FakeResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise requests.exceptions.ConnectionError("offline")
        return FakeResponse({"embeddings": [[0.0] * 1024]})

    monkeypatch.setattr(requests, "post", fake_post)

    labels = {"model": "test-embedding-model"}
    retries_before = REGISTRY.get_sample_value("application_embedding_retries_total", labels) or 0
    assert len(_provider(retries=1).embed("valid input")) == 1024
    assert call_count == 2
    assert REGISTRY.get_sample_value("application_embedding_retries_total", labels) == (
        retries_before + 1
    )


def test_retry_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    call_count = 0

    def fake_post(*args: object, **kwargs: object) -> FakeResponse:
        nonlocal call_count
        call_count += 1
        raise requests.exceptions.Timeout("slow")

    monkeypatch.setattr(requests, "post", fake_post)

    with pytest.raises(EmbeddingTimeoutError):
        _provider(retries=1).embed("valid input")

    assert call_count == 2


def test_logs_do_not_contain_input_or_embedding(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    private_text = "private evidence text"
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: FakeResponse({"embeddings": [[0.5] * 1024]}),
    )

    with caplog.at_level("INFO"):
        _provider().embed(private_text)

    messages = " ".join(record.message for record in caplog.records)
    assert private_text not in messages
    assert str([0.5] * 1024) not in messages
    assert "'dimensions': 1024" in messages


def test_failed_event_contains_operation_and_attempt_duration(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: (_ for _ in ()).throw(requests.exceptions.Timeout("private")),
    )

    model = "test-embedding-model"
    labels = {"model": model}
    requests_before = REGISTRY.get_sample_value("application_embedding_requests_total", labels) or 0
    failures_before = REGISTRY.get_sample_value("application_embedding_failures_total", labels) or 0
    histogram_before = (
        REGISTRY.get_sample_value(
            "application_embedding_request_duration_seconds_count",
            {**labels, "status": "failure"},
        )
        or 0
    )
    with caplog.at_level("INFO"), pytest.raises(EmbeddingTimeoutError):
        _provider().embed("sensitive embedding input")

    events = [record.msg for record in caplog.records if isinstance(record.msg, dict)]
    failed = next(item for item in events if item.get("event") == "embedding.request.failed")
    assert failed["attempt_duration_ms"] >= 0
    assert failed["duration_ms"] >= 0
    assert "sensitive embedding input" not in str(events)
    assert REGISTRY.get_sample_value("application_embedding_requests_total", labels) == (
        requests_before + 1
    )
    assert REGISTRY.get_sample_value("application_embedding_failures_total", labels) == (
        failures_before + 1
    )
    assert (
        REGISTRY.get_sample_value(
            "application_embedding_request_duration_seconds_count",
            {**labels, "status": "failure"},
        )
        == histogram_before + 1
    )
