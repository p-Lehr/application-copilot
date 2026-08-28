import json
from time import perf_counter
from typing import Any, TypeVar

import requests
from pydantic import BaseModel, ValidationError

from application_agent.config import Settings
from application_agent.errors import (
    InvalidStructuredOutputError,
    ModelTimeoutError,
    ModelUnavailableError,
)
from application_agent.metrics import (
    LLM_FAILURES_TOTAL,
    LLM_GENERATED_TOKENS_TOTAL,
    LLM_PROMPT_TOKENS_TOTAL,
    LLM_REQUEST_DURATION_SECONDS,
    LLM_REQUESTS_TOTAL,
    LLM_RETRIES_TOTAL,
)
from application_agent.observability import get_logger, record_model_call, record_retry

OutputT = TypeVar("OutputT", bound=BaseModel)

logger = get_logger(__name__)


class OllamaLLMProvider:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[OutputT],
    ) -> OutputT:
        payload: dict[str, Any] = {
            "model": self._settings.ollama_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "think": False,
            "format": output_schema.model_json_schema(),
            "options": {
                "temperature": self._settings.ollama_temperature,
                "num_predict": self._settings.ollama_num_predict,
                "num_ctx": self._settings.ollama_num_ctx,
            },
        }
        url = f"{self._settings.ollama_base_url.rstrip('/')}/api/chat"
        total_attempts = self._settings.ollama_max_retries + 1
        operation_started_at = perf_counter()
        record_model_call()
        LLM_REQUESTS_TOTAL.labels(model=self._settings.ollama_model).inc()

        for attempt in range(1, total_attempts + 1):
            attempt_started_at = perf_counter()
            logger.info(
                "llm.request.started",
                model=self._settings.ollama_model,
                prompt_name=output_schema.__name__,
                prompt_version="v1",
                attempt=attempt,
                max_attempts=total_attempts,
            )
            try:
                result, provider_timings = self._request(url, payload, output_schema)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
                if isinstance(exc, requests.exceptions.Timeout):
                    transport_error: ModelUnavailableError | ModelTimeoutError = ModelTimeoutError(
                        "Ollama model request timed out."
                    )
                else:
                    transport_error = ModelUnavailableError("Ollama is not reachable.")
                if attempt < total_attempts:
                    self._log_retry(attempt, total_attempts, transport_error, attempt_started_at)
                    continue
                self._log_failure(
                    attempt,
                    total_attempts,
                    transport_error,
                    attempt_started_at,
                    operation_started_at,
                )
                raise transport_error from exc
            except requests.exceptions.HTTPError as exc:
                http_error = ModelUnavailableError("Ollama returned an HTTP error.")
                status_code = exc.response.status_code if exc.response is not None else None
                if attempt < total_attempts and (
                    status_code == 429 or status_code is None or status_code >= 500
                ):
                    self._log_retry(attempt, total_attempts, http_error, attempt_started_at)
                    continue
                self._log_failure(
                    attempt, total_attempts, http_error, attempt_started_at, operation_started_at
                )
                raise http_error from exc
            except InvalidStructuredOutputError as structured_output_error:
                if attempt < total_attempts:
                    self._log_retry(
                        attempt, total_attempts, structured_output_error, attempt_started_at
                    )
                    continue
                self._log_failure(
                    attempt,
                    total_attempts,
                    structured_output_error,
                    attempt_started_at,
                    operation_started_at,
                )
                raise
            except (
                requests.exceptions.JSONDecodeError,
                ValueError,
                TypeError,
            ) as exc:
                mapped_output_error = InvalidStructuredOutputError(
                    "Ollama returned output that does not match the requested schema."
                )
                if attempt < total_attempts:
                    self._log_retry(
                        attempt, total_attempts, mapped_output_error, attempt_started_at
                    )
                    continue
                self._log_failure(
                    attempt,
                    total_attempts,
                    mapped_output_error,
                    attempt_started_at,
                    operation_started_at,
                )
                raise mapped_output_error from exc

            duration_seconds = perf_counter() - operation_started_at
            LLM_REQUEST_DURATION_SECONDS.labels(
                model=self._settings.ollama_model, status="success"
            ).observe(duration_seconds)
            prompt_tokens = provider_timings.get("ollama_prompt_eval_count")
            if isinstance(prompt_tokens, int):
                LLM_PROMPT_TOKENS_TOTAL.labels(model=self._settings.ollama_model).inc(prompt_tokens)
            generated_tokens = provider_timings.get("ollama_eval_count")
            if isinstance(generated_tokens, int):
                LLM_GENERATED_TOKENS_TOTAL.labels(model=self._settings.ollama_model).inc(
                    generated_tokens
                )
            logger.info(
                "llm.request.completed",
                model=self._settings.ollama_model,
                prompt_name=output_schema.__name__,
                prompt_version="v1",
                attempt=attempt,
                max_attempts=total_attempts,
                status="succeeded",
                attempt_duration_ms=self._elapsed_ms(attempt_started_at),
                duration_ms=round(duration_seconds * 1000, 3),
                **provider_timings,
            )
            return result

        raise AssertionError("Retry loop terminated unexpectedly.")

    def _request(
        self,
        url: str,
        payload: dict[str, Any],
        output_schema: type[OutputT],
    ) -> tuple[OutputT, dict[str, int | float]]:
        response = requests.post(
            url,
            json=payload,
            timeout=(
                self._settings.ollama_connect_timeout,
                self._settings.ollama_read_timeout,
            ),
        )
        response.raise_for_status()
        response_data: object = response.json()
        if not isinstance(response_data, dict):
            raise TypeError("Ollama response is not a JSON object.")
        message = response_data.get("message")
        if not isinstance(message, dict):
            raise TypeError("Ollama response does not contain a message object.")
        content = message.get("content")
        if not isinstance(content, str):
            raise TypeError("Ollama response content is not a string.")
        done_reason = response_data.get("done_reason")
        safe_done_reason = done_reason if isinstance(done_reason, str) else None
        logger.debug(
            "llm.response.received",
            response_text_length=len(content),
            done_reason=safe_done_reason,
        )
        try:
            result = output_schema.model_validate_json(content)
        except ValidationError as error:
            logger.warning(
                "llm.schema_validation.failed",
                model=self._settings.ollama_model,
                prompt_name=output_schema.__name__,
                prompt_version="v1",
                error_type=type(error).__name__,
            )
            diagnostics = self._validation_diagnostics(
                error,
                done_reason=safe_done_reason,
                response_text_length=len(content),
            )
            raise InvalidStructuredOutputError(
                "Ollama returned output that does not match the requested schema. "
                f"validation_errors={self._safe_validation_errors(error)} "
                f"diagnostics={json.dumps(diagnostics, ensure_ascii=False)}",
                diagnostics=diagnostics,
            ) from error
        return result, self._provider_timings(response_data)

    @staticmethod
    def _provider_timings(response_data: dict[str, Any]) -> dict[str, int | float]:
        timings: dict[str, int | float] = {}
        for source_name in (
            "total_duration",
            "load_duration",
            "prompt_eval_duration",
            "eval_duration",
        ):
            value = response_data.get(source_name)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                timings[f"ollama_{source_name}_ms"] = round(value / 1_000_000, 3)
        for count_name in ("prompt_eval_count", "eval_count"):
            value = response_data.get(count_name)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                timings[f"ollama_{count_name}"] = value
        return timings

    @staticmethod
    def _elapsed_ms(started_at: float) -> float:
        return round((perf_counter() - started_at) * 1000, 3)

    @staticmethod
    def _safe_validation_errors(error: ValidationError) -> str:
        details = [
            {
                "loc": list(detail["loc"]),
                "type": detail["type"],
                "msg": detail["msg"],
            }
            for detail in error.errors(include_url=False, include_input=False)
        ]
        return json.dumps(details, ensure_ascii=False)

    @classmethod
    def _validation_diagnostics(
        cls,
        error: ValidationError,
        *,
        done_reason: str | None,
        response_text_length: int,
    ) -> dict[str, object]:
        validation_errors = [
            {
                "loc": list(detail["loc"]),
                "type": detail["type"],
                "msg": detail["msg"],
            }
            for detail in error.errors(include_url=False, include_input=False)
        ]
        incomplete_markers = ("eof", "end of input", "unterminated", "unexpected end")
        response_appears_incomplete = any(
            detail["type"] == "json_invalid"
            and any(marker in str(detail["msg"]).casefold() for marker in incomplete_markers)
            for detail in validation_errors
        )
        return {
            "validation_errors": validation_errors,
            "done_reason": done_reason,
            "response_text_length": response_text_length,
            "response_appears_incomplete": response_appears_incomplete,
        }

    def _log_retry(
        self, attempt: int, total_attempts: int, error: Exception, attempt_started_at: float
    ) -> None:
        record_retry()
        LLM_RETRIES_TOTAL.labels(model=self._settings.ollama_model).inc()
        logger.warning(
            "llm.request.retrying",
            model=self._settings.ollama_model,
            attempt=attempt,
            max_attempts=total_attempts,
            error_type=type(error).__name__,
            attempt_duration_ms=self._elapsed_ms(attempt_started_at),
        )

    def _log_failure(
        self,
        attempt: int,
        total_attempts: int,
        error: Exception,
        attempt_started_at: float,
        operation_started_at: float,
    ) -> None:
        duration_seconds = perf_counter() - operation_started_at
        LLM_FAILURES_TOTAL.labels(model=self._settings.ollama_model).inc()
        LLM_REQUEST_DURATION_SECONDS.labels(
            model=self._settings.ollama_model, status="failure"
        ).observe(duration_seconds)
        logger.error(
            "llm.request.failed",
            model=self._settings.ollama_model,
            attempt=attempt,
            max_attempts=total_attempts,
            error_type=type(error).__name__,
            attempt_duration_ms=self._elapsed_ms(attempt_started_at),
            duration_ms=round(duration_seconds * 1000, 3),
        )
