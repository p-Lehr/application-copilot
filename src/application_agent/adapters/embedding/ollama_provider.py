import logging
import math
from time import monotonic
from typing import Any

import requests

from application_agent.config import Settings
from application_agent.embedding import EVIDENCE_EMBEDDING_DIMENSIONS
from application_agent.errors import (
    EmbeddingModelUnavailableError,
    EmbeddingTimeoutError,
    InvalidEmbeddingOutputError,
)

logger = logging.getLogger(__name__)


class OllamaEmbeddingProvider:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def embed(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Embedding input must not be empty.")

        url = f"{self._settings.ollama_base_url.rstrip('/')}/api/embed"
        payload = {"model": self._settings.ollama_embedding_model, "input": text}
        total_attempts = self._settings.ollama_max_retries + 1

        for attempt in range(1, total_attempts + 1):
            started_at = monotonic()
            logger.info(
                "Embedding request started model=%s attempt=%d/%d",
                self._settings.ollama_embedding_model,
                attempt,
                total_attempts,
            )
            try:
                embedding = self._request(url, payload)
            except requests.exceptions.Timeout as exc:
                timeout_error = EmbeddingTimeoutError("Ollama embedding request timed out.")
                if attempt < total_attempts:
                    self._log_retry(attempt, total_attempts, timeout_error)
                    continue
                self._log_failure(attempt, total_attempts, timeout_error)
                raise timeout_error from exc
            except requests.exceptions.ConnectionError as exc:
                unavailable_error = EmbeddingModelUnavailableError("Ollama is not reachable.")
                if attempt < total_attempts:
                    self._log_retry(attempt, total_attempts, unavailable_error)
                    continue
                self._log_failure(attempt, total_attempts, unavailable_error)
                raise unavailable_error from exc
            except requests.exceptions.HTTPError as exc:
                http_error = EmbeddingModelUnavailableError("Ollama returned an HTTP error.")
                status_code = exc.response.status_code if exc.response is not None else None
                if attempt < total_attempts and (
                    status_code == 429 or status_code is None or status_code >= 500
                ):
                    self._log_retry(attempt, total_attempts, http_error)
                    continue
                self._log_failure(attempt, total_attempts, http_error)
                raise http_error from exc
            except (
                requests.exceptions.JSONDecodeError,
                InvalidEmbeddingOutputError,
                TypeError,
                ValueError,
            ) as exc:
                output_error = InvalidEmbeddingOutputError("Ollama returned an invalid embedding.")
                if attempt < total_attempts:
                    self._log_retry(attempt, total_attempts, output_error)
                    continue
                self._log_failure(attempt, total_attempts, output_error)
                raise output_error from exc

            logger.info(
                "Embedding generated model=%s dimensions=%d duration_seconds=%.3f",
                self._settings.ollama_embedding_model,
                len(embedding),
                monotonic() - started_at,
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

    def _log_retry(self, attempt: int, total_attempts: int, error: Exception) -> None:
        logger.warning(
            "Embedding request failed; retrying model=%s attempt=%d/%d error=%s",
            self._settings.ollama_embedding_model,
            attempt,
            total_attempts,
            type(error).__name__,
        )

    def _log_failure(self, attempt: int, total_attempts: int, error: Exception) -> None:
        logger.error(
            "Embedding request failed permanently model=%s attempt=%d/%d error=%s",
            self._settings.ollama_embedding_model,
            attempt,
            total_attempts,
            type(error).__name__,
        )
