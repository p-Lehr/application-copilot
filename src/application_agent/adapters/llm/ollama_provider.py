import json
import logging
from typing import Any, TypeVar

import requests
from pydantic import BaseModel, ValidationError

from application_agent.config import Settings
from application_agent.errors import (
    InvalidStructuredOutputError,
    ModelTimeoutError,
    ModelUnavailableError,
)

OutputT = TypeVar("OutputT", bound=BaseModel)

logger = logging.getLogger(__name__)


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

        for attempt in range(1, total_attempts + 1):
            logger.info(
                "Ollama request started model=%s attempt=%d/%d",
                self._settings.ollama_model,
                attempt,
                total_attempts,
            )
            try:
                result = self._request(url, payload, output_schema)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
                if isinstance(exc, requests.exceptions.Timeout):
                    transport_error: ModelUnavailableError | ModelTimeoutError = ModelTimeoutError(
                        "Ollama model request timed out."
                    )
                else:
                    transport_error = ModelUnavailableError("Ollama is not reachable.")
                if attempt < total_attempts:
                    self._log_retry(attempt, total_attempts, transport_error)
                    continue
                self._log_failure(attempt, total_attempts, transport_error)
                raise transport_error from exc
            except requests.exceptions.HTTPError as exc:
                http_error = ModelUnavailableError("Ollama returned an HTTP error.")
                status_code = exc.response.status_code if exc.response is not None else None
                if attempt < total_attempts and (
                    status_code == 429 or status_code is None or status_code >= 500
                ):
                    self._log_retry(attempt, total_attempts, http_error)
                    continue
                self._log_failure(attempt, total_attempts, http_error)
                raise http_error from exc
            except InvalidStructuredOutputError as structured_output_error:
                if attempt < total_attempts:
                    self._log_retry(attempt, total_attempts, structured_output_error)
                    continue
                self._log_failure(attempt, total_attempts, structured_output_error)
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
                    self._log_retry(attempt, total_attempts, mapped_output_error)
                    continue
                self._log_failure(attempt, total_attempts, mapped_output_error)
                raise mapped_output_error from exc

            logger.info(
                "Ollama request succeeded model=%s attempt=%d/%d",
                self._settings.ollama_model,
                attempt,
                total_attempts,
            )
            return result

        raise AssertionError("Retry loop terminated unexpectedly.")

    def _request(
        self,
        url: str,
        payload: dict[str, Any],
        output_schema: type[OutputT],
    ) -> OutputT:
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
            "Ollama structured response received response_text_length=%d done_reason=%s",
            len(content),
            safe_done_reason,
        )
        try:
            return output_schema.model_validate_json(content)
        except ValidationError as error:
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

    def _log_retry(self, attempt: int, total_attempts: int, error: Exception) -> None:
        logger.warning(
            "Ollama request failed; retrying model=%s attempt=%d/%d error=%s",
            self._settings.ollama_model,
            attempt,
            total_attempts,
            type(error).__name__,
        )

    def _log_failure(self, attempt: int, total_attempts: int, error: Exception) -> None:
        logger.error(
            "Ollama request failed permanently model=%s attempt=%d/%d error=%s",
            self._settings.ollama_model,
            attempt,
            total_attempts,
            type(error).__name__,
        )
