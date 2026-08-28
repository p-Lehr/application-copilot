from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str | None = None

    # Observability
    log_level: str = "INFO"
    log_console: bool = False

    # Candidate profile
    candidate_profile_path: Path = Path("data/profiles/patrick_profile.json")

    # LLM Provider
    llm_provider: str = "ollama"
    requirement_parser_batch_size: int = Field(default=5, ge=1)

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:9b"
    ollama_embedding_model: str = "qwen3-embedding:0.6b"
    ollama_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    ollama_num_predict: int = Field(default=8192, ge=1)
    ollama_num_ctx: int = Field(default=16384, ge=1)

    ollama_connect_timeout: float = Field(default=5.0, gt=0)
    ollama_read_timeout: float = Field(default=600.0, gt=0)
    ollama_max_retries: int = Field(default=2, ge=0)
