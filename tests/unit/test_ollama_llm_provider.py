from typing import Any

import pytest
import requests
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
    assert any(f"response_text_length={len(raw_output)}" in message for message in debug_messages)
    assert all("secret system prompt" not in message for message in debug_messages)
    assert all("private candidate profile" not in message for message in debug_messages)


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
