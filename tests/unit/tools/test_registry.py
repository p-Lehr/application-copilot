import pytest

from application_agent.errors import DuplicateToolNameError, UnknownToolError
from application_agent.tools import CalculateFitScoreTool, ToolRegistry

from .test_calculate_fit_score import StubFitScorer, score


def test_register_get_list_and_schema_metadata() -> None:
    tool = CalculateFitScoreTool(StubFitScorer(score()))
    registry = ToolRegistry()

    registry.register(tool)

    assert registry.get("calculate_fit_score") is tool
    assert registry.contains("calculate_fit_score")
    assert not registry.contains("unknown")
    assert registry.names() == ("calculate_fit_score",)
    definition = registry.definitions()[0]
    assert definition.name == tool.name
    assert definition.description == tool.description
    assert definition.input_schema == tool.input_model.model_json_schema()
    assert definition.output_schema == tool.output_model.model_json_schema()


def test_duplicate_name_is_rejected() -> None:
    registry = ToolRegistry()
    registry.register(CalculateFitScoreTool(StubFitScorer(score())))

    with pytest.raises(DuplicateToolNameError, match="already registered"):
        registry.register(CalculateFitScoreTool(StubFitScorer(score())))


def test_unknown_and_unregistered_tools_are_unreachable() -> None:
    registry = ToolRegistry()

    with pytest.raises(UnknownToolError, match="Unknown tool"):
        registry.get("calculate_fit_score")

    with pytest.raises(UnknownToolError):
        registry.get("application_agent.scoring.FitScorer")
