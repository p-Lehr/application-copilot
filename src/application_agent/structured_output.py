from collections.abc import Callable

from pydantic import BaseModel, Field, ValidationError

MAX_RETRIES = 2


class TopicAnalysis(BaseModel):
    topic: str
    difficulty: int = Field(ge=1, le=5)
    summary: str


def validate_topic_analysis(content: str) -> TopicAnalysis:
    return TopicAnalysis.model_validate_json(content)


def request_valid_topic_analysis(
    get_content: Callable[[], str],
    max_retries: int = MAX_RETRIES,
) -> TopicAnalysis | None:
    for attempt in range(max_retries + 1):
        content = get_content()

        try:
            return validate_topic_analysis(content)
        except ValidationError:
            if attempt == max_retries:
                return None

    return None
