"""Manual connectivity test for the local Ollama API."""

from __future__ import annotations

import json
import sys
from typing import Final, cast
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

OLLAMA_GENERATE_URL: Final = "http://localhost:11434/api/generate"
MODEL_NAME: Final = "qwen3.5:4b"
REQUEST_TIMEOUT_SECONDS: Final = 180.0


class OllamaSmokeTestError(RuntimeError):
    """Raised when the manual Ollama connectivity test fails."""


def generate_response(prompt: str) -> str:
    """Send a prompt to Ollama and return the generated response text."""

    payload: dict[str, object] = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "think": False,
    }

    request = Request(
        OLLAMA_GENERATE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            raw_response = response.read()
    except HTTPError as error:
        error_body = error.read().decode("utf-8", errors="replace")
        raise OllamaSmokeTestError(f"Ollama returned HTTP {error.code}: {error_body}") from error
    except URLError as error:
        raise OllamaSmokeTestError(
            f"Ollama is not reachable at {OLLAMA_GENERATE_URL}: {error.reason}"
        ) from error
    except TimeoutError as error:
        raise OllamaSmokeTestError(
            f"Ollama did not respond within {REQUEST_TIMEOUT_SECONDS} seconds."
        ) from error

    try:
        response_body = raw_response.decode("utf-8")
        response_data = cast(dict[str, object], json.loads(response_body))
    except UnicodeDecodeError as error:
        raise OllamaSmokeTestError("Ollama returned a response that is not valid UTF-8.") from error
    except json.JSONDecodeError as error:
        raise OllamaSmokeTestError("Ollama returned a response that is not valid JSON.") from error

    generated_text = response_data.get("response")
    request_finished = response_data.get("done")

    if not isinstance(generated_text, str) or not generated_text.strip():
        raise OllamaSmokeTestError("Ollama returned no usable text in the 'response' field.")

    if request_finished is not True:
        raise OllamaSmokeTestError("Ollama did not mark the non-streaming response as complete.")

    return generated_text.strip()


def main() -> int:
    """Run the manual Ollama connectivity test."""

    try:
        result = generate_response("Antworte exakt und ohne weitere Zeichen mit OLLAMA_PYTHON_OK.")
    except OllamaSmokeTestError as error:
        print(f"Smoke test failed: {error}", file=sys.stderr)
        return 1

    print(f"Model: {MODEL_NAME}")
    print(f"Response: {result}")
    print("Smoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
