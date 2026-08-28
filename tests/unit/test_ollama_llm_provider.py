from typing import Any

import pytest
import requests
from prometheus_client import REGISTRY
from pydantic import BaseModel, ValidationError

from application_agent.adapters.llm.ollama_provider import OllamaLLMProvider
from application_agent.config import Settings
from application_agent.errors import (
    InvalidStructuredOutputError,
    ModelTimeoutError,
    ModelUnavailableError,
)


class ExampleOutput(BaseModel):
    name: str
    score: int


class FakeResponse:
    def __init__(self, data: object | None = None) -> None:
        self._data = data or {"message": {"content": '{"name":"Docker","score":4}'}}

    def raise_for_status(self) -> None:
        pass

    def json(self) -> object:
        return self._data


def _events(caplog: pytest.LogCaptureFixture) -> list[dict[str, object]]:
    return [record.msg for record in caplog.records if isinstance(record.msg, dict)]


def _sample(name: str, labels: dict[str, str]) -> float:
    value = REGISTRY.get_sample_value(name, labels)
    return 0.0 if value is None else value


def test_ollama_provider_returns_structured_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_url = ""
    captured_json: object = None
    captured_timeout: tuple[float, float] | None = None

    def fake_post(
        url: str,
        *,
        json: Any,
        timeout: tuple[float, float],
    ) -> FakeResponse:
        nonlocal captured_url
        nonlocal captured_json
        nonlocal captured_timeout

        captured_url = url
        captured_json = json
        captured_timeout = timeout

        return FakeResponse()

    monkeypatch.setattr(
        requests,
        "post",
        fake_post,
    )

    settings = Settings(
        ollama_base_url="http://test-ollama:11434",
        ollama_model="test-model",
        ollama_temperature=0.25,
        ollama_num_predict=6144,
        ollama_connect_timeout=1.0,
        ollama_read_timeout=2.0,
        ollama_max_retries=0,
    )

    provider = OllamaLLMProvider(settings)

    result = provider.generate_structured(
        system_prompt="System prompt",
        user_prompt="User prompt",
        output_schema=ExampleOutput,
    )

    assert isinstance(result, ExampleOutput)
    assert result.name == "Docker"
    assert result.score == 4

    assert captured_url == "http://test-ollama:11434/api/chat"
    assert captured_timeout == (1.0, 2.0)

    assert isinstance(captured_json, dict)
    assert captured_json["model"] == "test-model"
    assert captured_json["stream"] is False
    assert captured_json["think"] is False
    assert captured_json["options"] == {
        "temperature": 0.25,
        "num_predict": 6144,
        "num_ctx": 16384,
    }
    assert "seed" not in captured_json["options"]


@pytest.mark.parametrize(
    ("source_error", "expected_error"),
    [
        (requests.exceptions.ConnectionError("offline"), ModelUnavailableError),
        (requests.exceptions.Timeout("slow"), ModelTimeoutError),
    ],
)
def test_transport_error_is_mapped_with_exception_chaining(
    monkeypatch: pytest.MonkeyPatch,
    source_error: requests.exceptions.RequestException,
    expected_error: type[Exception],
) -> None:
    def fake_post(*args: object, **kwargs: object) -> FakeResponse:
        raise source_error

    monkeypatch.setattr(requests, "post", fake_post)
    provider = OllamaLLMProvider(Settings(ollama_max_retries=0))

    with pytest.raises(expected_error) as error_info:
        provider.generate_structured(
            system_prompt="secret system prompt",
            user_prompt="private profile data",
            output_schema=ExampleOutput,
        )

    assert error_info.value.__cause__ is source_error


def test_retry_succeeds_after_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    call_count = 0

    def fake_post(*args: object, **kwargs: object) -> FakeResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise requests.exceptions.ConnectionError("offline")
        return FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    provider = OllamaLLMProvider(Settings(ollama_max_retries=1))

    result = provider.generate_structured(
        system_prompt="system", user_prompt="user", output_schema=ExampleOutput
    )

    assert result.name == "Docker"
    assert call_count == 2


def test_exhausted_retries_raise_last_error(monkeypatch: pytest.MonkeyPatch) -> None:
    errors = [
        requests.exceptions.ConnectionError("first"),
        requests.exceptions.ConnectionError("last"),
    ]

    def fake_post(*args: object, **kwargs: object) -> FakeResponse:
        raise errors.pop(0)

    monkeypatch.setattr(requests, "post", fake_post)
    provider = OllamaLLMProvider(Settings(ollama_max_retries=1))

    with pytest.raises(ModelUnavailableError) as error_info:
        provider.generate_structured(
            system_prompt="system", user_prompt="user", output_schema=ExampleOutput
        )

    assert isinstance(error_info.value.__cause__, requests.exceptions.ConnectionError)
    assert str(error_info.value.__cause__) == "last"
    assert errors == []


def test_invalid_structured_output_is_retried_then_mapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_count = 0

    def fake_post(*args: object, **kwargs: object) -> FakeResponse:
        nonlocal call_count
        call_count += 1
        return FakeResponse({"message": {"content": '{"name":"Docker"}'}})

    monkeypatch.setattr(requests, "post", fake_post)
    provider = OllamaLLMProvider(Settings(ollama_max_retries=1))

    with pytest.raises(InvalidStructuredOutputError) as error_info:
        provider.generate_structured(
            system_prompt="system", user_prompt="user", output_schema=ExampleOutput
        )

    assert isinstance(error_info.value.__cause__, Exception)
    assert call_count == 2


def test_validation_error_details_are_preserved_without_prompt_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_count = 0

    def fake_post(*args: object, **kwargs: object) -> FakeResponse:
        nonlocal call_count
        call_count += 1
        return FakeResponse({"message": {"content": '{"name":"Docker"}'}})

    monkeypatch.setattr(requests, "post", fake_post)
    provider = OllamaLLMProvider(Settings(ollama_max_retries=1))

    with pytest.raises(InvalidStructuredOutputError) as error_info:
        provider.generate_structured(
            system_prompt="secret system prompt",
            user_prompt="private candidate profile",
            output_schema=ExampleOutput,
        )

    message = str(error_info.value)
    assert '"loc": ["score"]' in message
    assert '"type": "missing"' in message
    assert '"msg": "Field required"' in message
    assert "validation_errors=" in message
    assert "secret system prompt" not in message
    assert "private candidate profile" not in message
    assert isinstance(error_info.value.__cause__, ValidationError)
    assert error_info.value.diagnostics is not None
    assert error_info.value.diagnostics["response_text_length"] == len('{"name":"Docker"}')
    assert error_info.value.diagnostics["done_reason"] is None
    assert error_info.value.diagnostics["response_appears_incomplete"] is False
    assert call_count == 2


def test_debug_log_contains_only_safe_response_metadata(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raw_output = '{"name":"Docker"}'

    def fake_post(*args: object, **kwargs: object) -> FakeResponse:
        return FakeResponse({"message": {"content": raw_output}})

    monkeypatch.setattr(requests, "post", fake_post)
    provider = OllamaLLMProvider(Settings(ollama_max_retries=0))

    with caplog.at_level("DEBUG"), pytest.raises(InvalidStructuredOutputError):
        provider.generate_structured(
            system_prompt="secret system prompt",
            user_prompt="private candidate profile",
            output_schema=ExampleOutput,
        )

    debug_messages = [record.message for record in caplog.records if record.levelname == "DEBUG"]
    assert all(raw_output not in message for message in debug_messages)
    assert any(
        f"'response_text_length': {len(raw_output)}" in message for message in debug_messages
    )
    assert all("secret system prompt" not in message for message in debug_messages)
    assert all("private candidate profile" not in message for message in debug_messages)


def test_schema_validation_event_contains_only_safe_metadata(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raw_output = '{"name":"private output without score"}'
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: FakeResponse({"message": {"content": raw_output}}),
    )

    with caplog.at_level("INFO"), pytest.raises(InvalidStructuredOutputError):
        OllamaLLMProvider(
            Settings(ollama_model="safe-model", ollama_max_retries=0)
        ).generate_structured(
            system_prompt="secret system prompt",
            user_prompt="private candidate profile",
            output_schema=ExampleOutput,
        )

    events = [record.msg for record in caplog.records if isinstance(record.msg, dict)]
    failed = next(event for event in events if event.get("event") == "llm.schema_validation.failed")
    assert failed["model"] == "safe-model"
    assert failed["prompt_name"] == "ExampleOutput"
    assert failed["prompt_version"] == "v1"
    assert failed["error_type"] == "ValidationError"
    assert raw_output not in str(failed)
    assert "secret system prompt" not in str(failed)
    assert "private candidate profile" not in str(failed)
    assert "validation_errors" not in str(failed)


def test_incomplete_json_diagnostics_include_done_reason_and_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_output = '{"name":"Docker","score":'

    def fake_post(*args: object, **kwargs: object) -> FakeResponse:
        return FakeResponse(
            {
                "message": {"content": raw_output},
                "done_reason": "length",
            }
        )

    monkeypatch.setattr(requests, "post", fake_post)
    provider = OllamaLLMProvider(Settings(ollama_max_retries=0))

    with pytest.raises(InvalidStructuredOutputError) as error_info:
        provider.generate_structured(
            system_prompt="system",
            user_prompt="private input",
            output_schema=ExampleOutput,
        )

    diagnostics = error_info.value.diagnostics
    assert diagnostics is not None
    assert diagnostics["done_reason"] == "length"
    assert diagnostics["response_text_length"] == len(raw_output)
    assert diagnostics["response_appears_incomplete"] is True
    validation_errors = diagnostics["validation_errors"]
    assert isinstance(validation_errors, list)
    assert validation_errors[0]["type"] == "json_invalid"
    assert validation_errors[0]["loc"] == []
    assert "EOF" in validation_errors[0]["msg"]


def test_success_logs_operation_attempt_and_converted_ollama_timings(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: FakeResponse(
            {
                "message": {"content": '{"name":"Docker","score":4}'},
                "total_duration": 12_345_678,
                "load_duration": 2_000_000,
                "prompt_eval_duration": 3_500_000,
                "eval_duration": 6_000_000,
                "prompt_eval_count": 42,
                "eval_count": 17,
            }
        ),
    )

    model = Settings().ollama_model
    requests_before = _sample("application_llm_requests_total", {"model": model})
    prompt_before = _sample("application_llm_prompt_tokens_total", {"model": model})
    generated_before = _sample("application_llm_generated_tokens_total", {"model": model})
    histogram_before = _sample(
        "application_llm_request_duration_seconds_count", {"model": model, "status": "success"}
    )
    with caplog.at_level("INFO"):
        OllamaLLMProvider(Settings(ollama_max_retries=0)).generate_structured(
            system_prompt="secret prompt",
            user_prompt="private profile",
            output_schema=ExampleOutput,
        )

    event = next(item for item in _events(caplog) if item.get("event") == "llm.request.completed")
    assert isinstance(event["duration_ms"], int | float)
    assert isinstance(event["attempt_duration_ms"], int | float)
    assert event["duration_ms"] >= 0
    assert event["attempt_duration_ms"] >= 0
    assert event["ollama_total_duration_ms"] == 12.346
    assert event["ollama_load_duration_ms"] == 2.0
    assert event["ollama_prompt_eval_duration_ms"] == 3.5
    assert event["ollama_eval_duration_ms"] == 6.0
    assert event["ollama_prompt_eval_count"] == 42
    assert event["ollama_eval_count"] == 17
    assert "secret prompt" not in str(event)
    assert "private profile" not in str(event)
    assert _sample("application_llm_requests_total", {"model": model}) == requests_before + 1
    assert _sample("application_llm_prompt_tokens_total", {"model": model}) == prompt_before + 42
    assert (
        _sample("application_llm_generated_tokens_total", {"model": model}) == generated_before + 17
    )
    assert (
        _sample(
            "application_llm_request_duration_seconds_count",
            {"model": model, "status": "success"},
        )
        == histogram_before + 1
    )


def test_retry_and_terminal_failure_have_separate_nonnegative_durations(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            requests.exceptions.ConnectionError("private transport detail")
        ),
    )

    model = Settings().ollama_model
    requests_before = _sample("application_llm_requests_total", {"model": model})
    retries_before = _sample("application_llm_retries_total", {"model": model})
    failures_before = _sample("application_llm_failures_total", {"model": model})
    histogram_before = _sample(
        "application_llm_request_duration_seconds_count", {"model": model, "status": "failure"}
    )
    with caplog.at_level("INFO"), pytest.raises(ModelUnavailableError):
        OllamaLLMProvider(Settings(ollama_max_retries=1)).generate_structured(
            system_prompt="secret prompt",
            user_prompt="private profile",
            output_schema=ExampleOutput,
        )

    events = _events(caplog)
    retry = next(item for item in events if item.get("event") == "llm.request.retrying")
    failed = next(item for item in events if item.get("event") == "llm.request.failed")
    assert isinstance(retry["attempt_duration_ms"], int | float)
    assert isinstance(failed["attempt_duration_ms"], int | float)
    assert isinstance(failed["duration_ms"], int | float)
    assert retry["attempt_duration_ms"] >= 0
    assert failed["attempt_duration_ms"] >= 0
    assert failed["duration_ms"] >= 0
    assert "private transport detail" not in str(events)
    assert _sample("application_llm_requests_total", {"model": model}) == requests_before + 1
    assert _sample("application_llm_retries_total", {"model": model}) == retries_before + 1
    assert _sample("application_llm_failures_total", {"model": model}) == failures_before + 1
    assert (
        _sample(
            "application_llm_request_duration_seconds_count",
            {"model": model, "status": "failure"},
        )
        == histogram_before + 1
    )
