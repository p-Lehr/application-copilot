import math
from time import perf_counter
from typing import Any

import requests

from application_agent.config import Settings
from application_agent.embedding import EVIDENCE_EMBEDDING_DIMENSIONS
from application_agent.errors import (
    EmbeddingModelUnavailableError,
    EmbeddingTimeoutError,
    InvalidEmbeddingOutputError,
)
from application_agent.metrics import (
    EMBEDDING_FAILURES_TOTAL,
    EMBEDDING_REQUEST_DURATION_SECONDS,
    EMBEDDING_REQUESTS_TOTAL,
    EMBEDDING_RETRIES_TOTAL,
)
from application_agent.observability import get_logger, record_embedding_call, record_retry

logger = get_logger(__name__)


class OllamaEmbeddingProvider:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def embed(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Embedding input must not be empty.")

        url = f"{self._settings.ollama_base_url.rstrip('/')}/api/embed"
        payload = {"model": self._settings.ollama_embedding_model, "input": text}
        total_attempts = self._settings.ollama_max_retries + 1
        operation_started_at = perf_counter()
        record_embedding_call()
        EMBEDDING_REQUESTS_TOTAL.labels(model=self._settings.ollama_embedding_model).inc()

        for attempt in range(1, total_attempts + 1):
            attempt_started_at = perf_counter()
            logger.info(
                "embedding.request.started",
                model=self._settings.ollama_embedding_model,
                attempt=attempt,
                max_attempts=total_attempts,
            )
            try:
                embedding = self._request(url, payload)
            except requests.exceptions.Timeout as exc:
                timeout_error = EmbeddingTimeoutError("Ollama embedding request timed out.")
                if attempt < total_attempts:
                    self._log_retry(attempt, total_attempts, timeout_error, attempt_started_at)
                    continue
                self._log_failure(
                    attempt, total_attempts, timeout_error, attempt_started_at, operation_started_at
                )
                raise timeout_error from exc
            except requests.exceptions.ConnectionError as exc:
                unavailable_error = EmbeddingModelUnavailableError("Ollama is not reachable.")
                if attempt < total_attempts:
                    self._log_retry(attempt, total_attempts, unavailable_error, attempt_started_at)
                    continue
                self._log_failure(
                    attempt,
                    total_attempts,
                    unavailable_error,
                    attempt_started_at,
                    operation_started_at,
                )
                raise unavailable_error from exc
            except requests.exceptions.HTTPError as exc:
                http_error = EmbeddingModelUnavailableError("Ollama returned an HTTP error.")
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
            except (
                requests.exceptions.JSONDecodeError,
                InvalidEmbeddingOutputError,
                TypeError,
                ValueError,
            ) as exc:
                output_error = InvalidEmbeddingOutputError("Ollama returned an invalid embedding.")
                if attempt < total_attempts:
                    self._log_retry(attempt, total_attempts, output_error, attempt_started_at)
                    continue
                self._log_failure(
                    attempt, total_attempts, output_error, attempt_started_at, operation_started_at
                )
                raise output_error from exc

            duration_seconds = perf_counter() - operation_started_at
            EMBEDDING_REQUEST_DURATION_SECONDS.labels(
                model=self._settings.ollama_embedding_model, status="success"
            ).observe(duration_seconds)
            logger.info(
                "embedding.request.completed",
                model=self._settings.ollama_embedding_model,
                dimensions=len(embedding),
                attempt_duration_ms=self._elapsed_ms(attempt_started_at),
                duration_ms=round(duration_seconds * 1000, 3),
                status="succeeded",
            )
            return embedding

        raise AssertionError("Retry loop terminated unexpectedly.")

    def _request(self, url: str, payload: dict[str, str]) -> list[float]:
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
            raise InvalidEmbeddingOutputError("Ollama response is not a JSON object.")
        embeddings: Any = response_data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != 1:
            raise InvalidEmbeddingOutputError("Ollama response must contain exactly one embedding.")
        raw_embedding: Any = embeddings[0]
        if not isinstance(raw_embedding, list) or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in raw_embedding
        ):
            raise InvalidEmbeddingOutputError("Ollama embedding must be a numeric list.")
        embedding = [float(value) for value in raw_embedding]
        if len(embedding) != EVIDENCE_EMBEDDING_DIMENSIONS:
            raise InvalidEmbeddingOutputError(
                f"Ollama embedding must have {EVIDENCE_EMBEDDING_DIMENSIONS} dimensions."
            )
        if not all(math.isfinite(value) for value in embedding):
            raise InvalidEmbeddingOutputError("Ollama embedding must contain finite numbers.")
        return embedding

    @staticmethod
    def _elapsed_ms(started_at: float) -> float:
        return round((perf_counter() - started_at) * 1000, 3)

    def _log_retry(
        self, attempt: int, total_attempts: int, error: Exception, attempt_started_at: float
    ) -> None:
        record_retry()
        EMBEDDING_RETRIES_TOTAL.labels(model=self._settings.ollama_embedding_model).inc()
        logger.warning(
            "embedding.request.retrying",
            model=self._settings.ollama_embedding_model,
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
        EMBEDDING_FAILURES_TOTAL.labels(model=self._settings.ollama_embedding_model).inc()
        EMBEDDING_REQUEST_DURATION_SECONDS.labels(
            model=self._settings.ollama_embedding_model, status="failure"
        ).observe(duration_seconds)
        logger.error(
            "embedding.request.failed",
            model=self._settings.ollama_embedding_model,
            attempt=attempt,
            max_attempts=total_attempts,
            error_type=type(error).__name__,
            attempt_duration_ms=self._elapsed_ms(attempt_started_at),
            duration_ms=round(duration_seconds * 1000, 3),
        )
