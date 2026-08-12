import pytest
from pydantic import BaseModel, ValidationError

from application_agent.adapters.llm.fake_provider import FakeLLMProvider


class ExampleOutput(BaseModel):
    name: str
    score: int


def test_fake_provider_returns_requested_schema() -> None:
    provider = FakeLLMProvider(
        {
            "name": "Docker",
            "score": 4,
        }
    )

    result = provider.generate_structured(
        system_prompt="System prompt",
        user_prompt="User prompt",
        output_schema=ExampleOutput,
    )

    assert isinstance(result, ExampleOutput)
    assert result.name == "Docker"
    assert result.score == 4


def test_fake_provider_rejects_invalid_response_data() -> None:
    provider = FakeLLMProvider(
        {
            "name": "Docker",
        }
    )

    with pytest.raises(ValidationError):
        provider.generate_structured(
            system_prompt="System prompt",
            user_prompt="User prompt",
            output_schema=ExampleOutput,
        )
