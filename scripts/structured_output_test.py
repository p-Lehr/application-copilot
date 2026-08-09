from typing import Any

import requests

from application_agent.structured_output import (
    TopicAnalysis,
    request_valid_topic_analysis,
)

schema = TopicAnalysis.model_json_schema()

payload: dict[str, Any] = {
    "model": "qwen3.5:4b",
    "messages": [
        {
            "role": "user",
            "content": (
                "Analysiere das Thema Docker. "
                "Bewerte die Schwierigkeit für einen Python-Entwickler "
                "auf einer Skala von 1 bis 5 und gib eine kurze "
                "Zusammenfassung."
            ),
        }
    ],
    "stream": False,
    "format": schema,
}


def request_model_content() -> str:
    response = requests.post(
        "http://localhost:11434/api/chat",
        json=payload,
        timeout=(5, 180),
    )

    response.raise_for_status()

    response_data: dict[str, Any] = response.json()
    content = response_data["message"]["content"]

    if not isinstance(content, str):
        raise TypeError("Ollama response content must be a string.")

    print("Rohe Modellantwort:")
    print(content)

    return content


def main() -> None:
    analysis = request_valid_topic_analysis(request_model_content)

    if analysis is not None:
        print("\nValidiertes Pydantic-Objekt:")
        print(analysis)
    else:
        print("\nEs konnte keine gültige strukturierte Antwort erzeugt werden.")


if __name__ == "__main__":
    main()
