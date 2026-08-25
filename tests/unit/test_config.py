from pathlib import Path

import pytest
from pydantic import ValidationError

from application_agent.config import Settings


def test_settings_use_default_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)

    settings = Settings()

    assert settings.candidate_profile_path == Path("data/profiles/patrick_profile.json")
    assert settings.llm_provider == "ollama"
    assert settings.requirement_parser_batch_size == 5
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_model == "qwen3.5:9b"
    assert settings.ollama_embedding_model == "qwen3-embedding:0.6b"
    assert settings.ollama_temperature == 0.0
    assert settings.ollama_num_predict == 8192
    assert settings.ollama_connect_timeout == 5.0
    assert settings.ollama_read_timeout == 600.0
    assert settings.ollama_max_retries == 2


def test_settings_can_be_overridden_by_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)

    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.5:9b")
    monkeypatch.setenv("CANDIDATE_PROFILE_PATH", "/app/data/profiles/test_profile.json")
    monkeypatch.setenv("OLLAMA_EMBEDDING_MODEL", "embedding-test")
    monkeypatch.setenv("OLLAMA_READ_TIMEOUT", "240")
    monkeypatch.setenv("OLLAMA_TEMPERATURE", "0.25")
    monkeypatch.setenv("OLLAMA_NUM_PREDICT", "6144")
    monkeypatch.setenv("REQUIREMENT_PARSER_BATCH_SIZE", "7")

    settings = Settings()

    assert settings.candidate_profile_path == Path("/app/data/profiles/test_profile.json")
    assert settings.ollama_model == "qwen3.5:9b"
    assert settings.ollama_embedding_model == "embedding-test"
    assert settings.ollama_read_timeout == 240.0
    assert settings.ollama_temperature == 0.25
    assert settings.ollama_num_predict == 6144
    assert settings.requirement_parser_batch_size == 7


def test_invalid_requirement_parser_batch_size_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REQUIREMENT_PARSER_BATCH_SIZE", "0")

    with pytest.raises(ValidationError):
        Settings()


def test_invalid_timeout_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)

    monkeypatch.setenv("OLLAMA_READ_TIMEOUT", "-10")

    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.parametrize("temperature", ["-0.1", "2.1"])
def test_invalid_temperature_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    temperature: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OLLAMA_TEMPERATURE", temperature)

    with pytest.raises(ValidationError):
        Settings()
