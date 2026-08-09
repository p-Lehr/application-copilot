import pytest
from pydantic import ValidationError

from application_agent.structured_output import (
    MAX_RETRIES,
    request_valid_topic_analysis,
    validate_topic_analysis,
)


def test_valid_topic_analysis_is_accepted() -> None:
    content = """
    {
        "topic": "Docker",
        "difficulty": 3,
        "summary": "Docker verwendet Container."
    }
    """

    result = validate_topic_analysis(content)

    assert result.topic == "Docker"
    assert result.difficulty == 3
    assert result.summary == "Docker verwendet Container."


def test_difficulty_above_five_is_rejected() -> None:
    content = """
    {
        "topic": "Docker",
        "difficulty": 10,
        "summary": "Docker verwendet Container."
    }
    """

    with pytest.raises(ValidationError):
        validate_topic_analysis(content)


def test_missing_summary_is_rejected() -> None:
    content = """
    {
        "topic": "Docker",
        "difficulty": 3
    }
    """

    with pytest.raises(ValidationError):
        validate_topic_analysis(content)


def test_invalid_json_is_rejected() -> None:
    content = "Das ist überhaupt kein JSON."

    with pytest.raises(ValidationError):
        validate_topic_analysis(content)


def test_retry_after_invalid_response() -> None:
    responses = iter(
        [
            """
            {
                "topic": "Docker",
                "difficulty": 10,
                "summary": "Ungültige Antwort."
            }
            """,
            """
            {
                "topic": "Docker",
                "difficulty": 3,
                "summary": "Gültige Antwort."
            }
            """,
        ]
    )

    call_count = 0

    def fake_get_content() -> str:
        nonlocal call_count
        call_count += 1
        return next(responses)

    result = request_valid_topic_analysis(fake_get_content)

    assert result is not None
    assert result.difficulty == 3
    assert call_count == 2


def test_stop_after_maximum_retries() -> None:
    call_count = 0

    def fake_get_content() -> str:
        nonlocal call_count
        call_count += 1

        return """
        {
            "topic": "Docker",
            "difficulty": 10,
            "summary": "Immer ungültig."
        }
        """

    result = request_valid_topic_analysis(fake_get_content)

    assert result is None
    assert call_count == MAX_RETRIES + 1
