from typing import cast

import pytest
from pydantic import BaseModel, ValidationError

from application_agent.domain.models import CandidateProfile, RolePreferences
from application_agent.errors import PersistenceError, ResourceNotFoundError
from application_agent.tools import (
    LoadCandidateProfileInput,
    LoadCandidateProfileOutput,
    LoadCandidateProfileTool,
    Tool,
    ToolRegistry,
)


def candidate_profile() -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Software engineer",
        role_preferences=RolePreferences(preferred_roles=["Backend Engineer"]),
        constraints={"location": "Berlin"},
    )


class StubProfileRepository:
    def __init__(
        self,
        result: CandidateProfile | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.get_calls: list[str] = []

    def save(self, profile: CandidateProfile) -> None:
        raise AssertionError("The load tool must not save profiles")

    def get_by_profile_id(self, profile_id: str) -> CandidateProfile | None:
        self.get_calls.append(profile_id)
        if self.error is not None:
            raise self.error
        return self.result


def test_tool_contract_schema_and_safe_input_surface() -> None:
    tool = LoadCandidateProfileTool(StubProfileRepository(candidate_profile()))
    typed_tool = cast(Tool[LoadCandidateProfileInput, LoadCandidateProfileOutput], tool)
    registry = ToolRegistry()
    registry.register(tool)

    assert typed_tool.name == "load_candidate_profile"
    assert issubclass(typed_tool.input_model, BaseModel)
    assert issubclass(typed_tool.output_model, BaseModel)
    assert set(typed_tool.input_model.model_fields) == {"profile_id"}
    definition = registry.definitions()[0]
    assert definition.input_schema == typed_tool.input_model.model_json_schema()
    assert definition.output_schema == typed_tool.output_model.model_json_schema()
    assert set(definition.input_schema["properties"]) == {"profile_id"}


def test_tool_delegates_once_and_preserves_profile() -> None:
    expected = candidate_profile()
    repository = StubProfileRepository(expected)
    tool = LoadCandidateProfileTool(repository)

    output = tool.execute(LoadCandidateProfileInput(profile_id="profile-1"))

    assert repository.get_calls == ["profile-1"]
    assert output.candidate_profile is expected


@pytest.mark.parametrize("profile_id", ["", "   ", "\n\t"])
def test_empty_profile_id_is_rejected_by_pydantic(profile_id: str) -> None:
    with pytest.raises(ValidationError):
        LoadCandidateProfileInput(profile_id=profile_id)


def test_unknown_profile_raises_existing_not_found_error() -> None:
    tool = LoadCandidateProfileTool(StubProfileRepository())

    with pytest.raises(ResourceNotFoundError, match="Unknown profile profile-missing"):
        tool.execute(LoadCandidateProfileInput(profile_id="profile-missing"))


def test_repository_errors_are_not_swallowed() -> None:
    error = PersistenceError("controlled repository failure")
    tool = LoadCandidateProfileTool(StubProfileRepository(error=error))

    with pytest.raises(PersistenceError) as error_info:
        tool.execute(LoadCandidateProfileInput(profile_id="profile-1"))

    assert error_info.value is error
