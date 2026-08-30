"""Explicit allowlist and validated invocation boundary for agent tools."""

from collections.abc import Mapping
from typing import Any, cast

from pydantic import BaseModel, ValidationError

from application_agent.errors import (
    DuplicateToolNameError,
    ToolInputValidationError,
    ToolOutputValidationError,
    UnknownToolError,
)
from application_agent.tools.base import Tool, ToolDefinition, definition_for


class ToolRegistry:
    """Register and expose only deliberately supplied tool instances."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool[Any, Any]] = {}

    def register(self, tool: Tool[Any, Any]) -> None:
        if tool.name in self._tools:
            raise DuplicateToolNameError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool[Any, Any]:
        try:
            return self._tools[name]
        except KeyError as error:
            raise UnknownToolError(f"Unknown tool: {name}") from error

    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def contains(self, name: str) -> bool:
        """Return whether a name is inside the explicit registry allowlist."""

        return name in self._tools

    def definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(definition_for(tool) for tool in self._tools.values())

    def invoke(self, tool_name: str, arguments: Mapping[str, object]) -> BaseModel:
        """Validate raw arguments, execute an allowlisted tool, and validate its output."""

        tool = self.get(tool_name)
        try:
            tool_input = tool.input_model.model_validate(arguments)
        except ValidationError as error:
            raise ToolInputValidationError(f"Invalid input for tool '{tool_name}'") from error

        result = tool.execute(tool_input)

        try:
            return cast(BaseModel, tool.output_model.model_validate(result))
        except ValidationError as error:
            raise ToolOutputValidationError(f"Invalid output from tool '{tool_name}'") from error
