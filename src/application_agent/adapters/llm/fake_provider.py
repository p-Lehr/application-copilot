from typing import Any, TypeVar

from pydantic import BaseModel

OutputT = TypeVar("OutputT", bound=BaseModel)


class FakeLLMProvider:
    def __init__(self, response_data: dict[str, Any]) -> None:
        self._response_data = response_data
        self.call_count = 0
        self.last_system_prompt = ""
        self.last_user_prompt = ""

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[OutputT],
    ) -> OutputT:
        self.call_count += 1
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        return output_schema.model_validate(self._response_data)
