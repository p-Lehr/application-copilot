from application_agent.adapters.llm.ollama_provider import OllamaLLMProvider
from application_agent.config import Settings
from application_agent.structured_output import TopicAnalysis


def main() -> None:
    settings = Settings()
    provider = OllamaLLMProvider(settings)

    analysis = provider.generate_structured(
        system_prompt=(
            "Du analysierst technische Themen und antwortest "
            "ausschließlich im vorgegebenen strukturierten Format."
        ),
        user_prompt=(
            "Analysiere das Thema Docker. "
            "Bewerte die Schwierigkeit für einen Python-Entwickler "
            "auf einer Skala von 1 bis 5 und gib eine kurze "
            "Zusammenfassung."
        ),
        output_schema=TopicAnalysis,
    )

    print("\nValidiertes Pydantic-Objekt:")
    print(analysis)


if __name__ == "__main__":
    main()
