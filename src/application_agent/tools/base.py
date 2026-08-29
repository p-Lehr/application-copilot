"""Framework-neutral contracts and metadata for explicitly registered tools."""

from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel, covariant=True)


class Tool(Protocol[InputT, OutputT]):
    """Typed contract implemented by every agent tool."""

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def input_model(self) -> type[InputT]: ...

    @property
    def output_model(self) -> type[OutputT]: ...

    def execute(self, tool_input: InputT) -> OutputT:
        """Execute the tool with already validated input."""
        ...


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Serializable model-facing metadata derived from Pydantic contracts."""

    name: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


def definition_for(tool: Tool[Any, Any]) -> ToolDefinition:
    """Build metadata without introducing a framework-specific schema."""

    return ToolDefinition(
        name=tool.name,
        description=tool.description,
        input_schema=tool.input_model.model_json_schema(),
        output_schema=tool.output_model.model_json_schema(),
    )
