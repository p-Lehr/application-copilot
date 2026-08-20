"""Manual smoke test for the local Ollama embedding API."""

from application_agent.adapters.embedding import OllamaEmbeddingProvider
from application_agent.config import Settings
from application_agent.errors import EmbeddingProviderError


def main() -> int:
    settings = Settings()
    provider = OllamaEmbeddingProvider(settings)

    try:
        embedding = provider.embed("AWS Glue data pipeline optimization")
    except (EmbeddingProviderError, ValueError) as error:
        print(f"success: false ({type(error).__name__})")
        return 1

    print(f"model: {settings.ollama_embedding_model}")
    print(f"dimensions: {len(embedding)}")
    print("success: true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
