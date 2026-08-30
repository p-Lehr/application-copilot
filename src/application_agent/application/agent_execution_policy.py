"""Deterministic authorization and accounting policy for future agent tool calls."""

import hashlib
import json
from collections.abc import Mapping, Sequence

from pydantic import BaseModel

from application_agent.domain.enums import (
    AgentPhase,
    RequirementProgressStatus,
    ToolCallOutcome,
)
from application_agent.domain.models import AgentActionCandidate, AgentState, ToolCallRecord
from application_agent.errors import (
    AgentToolCallLimitError,
    AgentToolCallNotAllowedError,
)
from application_agent.tools.registry import ToolRegistry

type JsonPrimitive = str | int | float | bool | None
type FingerprintValue = (
    BaseModel | JsonPrimitive | Mapping[str, FingerprintValue] | Sequence[FingerprintValue]
)

_TERMINAL_PHASES = frozenset(
    {
        AgentPhase.COMPLETED,
        AgentPhase.COMPLETED_WITH_REVIEW,
        AgentPhase.REJECTED,
        AgentPhase.FAILED,
    }
)

_GLOBAL_TOOL_PHASES = {
    "load_candidate_profile": AgentPhase.PREPARING,
    "parse_job_advertisement": AgentPhase.PREPARING,
    "calculate_fit_score": AgentPhase.READY_FOR_SCORING,
    "save_analysis": AgentPhase.READY_TO_PERSIST,
}

_REQUIREMENT_TOOL_STATUSES = {
    "search_candidate_evidence": RequirementProgressStatus.PENDING,
    "match_requirement": RequirementProgressStatus.EVIDENCE_RETRIEVED,
    "validate_claims": RequirementProgressStatus.MATCHED,
    "request_human_review": RequirementProgressStatus.REVIEW_REQUIRED,
}

_STATUS_TO_REQUIREMENT_TOOL = {
    status: tool_name for tool_name, status in _REQUIREMENT_TOOL_STATUSES.items()
}

_MAX_ATTEMPTS = {
    **dict.fromkeys(_GLOBAL_TOOL_PHASES, 2),
    "search_candidate_evidence": 2,
    "match_requirement": 2,
    "validate_claims": 2,
    "request_human_review": 1,
}


def argument_fingerprint(arguments: FingerprintValue) -> str:
    """Return a stable SHA-256 identity without retaining the input payload."""

    canonical = json.dumps(
        _json_value(arguments),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _json_value(value: FingerprintValue) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_json_value(item) for item in value]
    return value


class AgentExecutionPolicy:
    """Authorize calls and append payload-free outcomes without invoking tools."""

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    @staticmethod
    def max_tool_calls(state: AgentState) -> int:
        return 8 + 7 * len(state.parsed_requirements)

    def assert_call_allowed(
        self,
        state: AgentState,
        tool_name: str,
        *,
        target_requirement_id: str | None,
        arguments: FingerprintValue,
    ) -> str:
        self._assert_operation_allowed(state, tool_name, target_requirement_id)
        fingerprint = argument_fingerprint(arguments)
        return fingerprint

    def available_actions(self, state: AgentState) -> tuple[AgentActionCandidate, ...]:
        """Derive possible actions in stable workflow and requirement order."""

        possible: list[AgentActionCandidate] = []
        if state.phase is AgentPhase.PREPARING:
            possible.extend(
                AgentActionCandidate(tool_name=tool_name)
                for tool_name in ("load_candidate_profile", "parse_job_advertisement")
            )
        elif state.phase in {AgentPhase.READY_FOR_SCORING, AgentPhase.READY_TO_PERSIST}:
            tool_name = (
                "calculate_fit_score"
                if state.phase is AgentPhase.READY_FOR_SCORING
                else "save_analysis"
            )
            possible.append(AgentActionCandidate(tool_name=tool_name))
        elif state.phase is AgentPhase.ANALYZING_REQUIREMENTS:
            possible.extend(
                AgentActionCandidate(
                    tool_name=_STATUS_TO_REQUIREMENT_TOOL[item.status],
                    target_requirement_id=item.requirement_id,
                )
                for item in state.requirement_progress
                if item.status in _STATUS_TO_REQUIREMENT_TOOL
            )

        return tuple(
            candidate for candidate in possible if self._is_operation_allowed(state, candidate)
        )

    def _assert_operation_allowed(
        self,
        state: AgentState,
        tool_name: str,
        target_requirement_id: str | None,
    ) -> None:
        if not self._registry.contains(tool_name) or tool_name not in _MAX_ATTEMPTS:
            raise AgentToolCallNotAllowedError("Tool is not in the execution allowlist")
        if state.phase in _TERMINAL_PHASES:
            raise AgentToolCallNotAllowedError("Terminal agent states cannot call tools")
        if state.tool_call_count >= self.max_tool_calls(state):
            raise AgentToolCallLimitError("Dynamic agent tool-call limit reached")
        self._validate_state_precondition(state, tool_name, target_requirement_id)

        operation_history = [
            record
            for record in state.tool_call_history
            if record.tool_name == tool_name
            and record.target_requirement_id == target_requirement_id
        ]
        if any(record.outcome is ToolCallOutcome.SUCCEEDED for record in operation_history):
            raise AgentToolCallNotAllowedError("Successful operation cannot be repeated")
        if len(operation_history) >= _MAX_ATTEMPTS[tool_name]:
            raise AgentToolCallNotAllowedError("Operation retry limit reached")
        if operation_history and operation_history[-1].outcome is not ToolCallOutcome.FAILED:
            raise AgentToolCallNotAllowedError("Retry requires a failed previous attempt")

    def _is_operation_allowed(self, state: AgentState, candidate: AgentActionCandidate) -> bool:
        try:
            self._assert_operation_allowed(
                state,
                candidate.tool_name,
                candidate.target_requirement_id,
            )
        except AgentToolCallNotAllowedError:
            return False
        return True

    def record_call(
        self,
        state: AgentState,
        tool_name: str,
        *,
        target_requirement_id: str | None,
        arguments: FingerprintValue,
        outcome: ToolCallOutcome,
    ) -> AgentState:
        fingerprint = self.assert_call_allowed(
            state,
            tool_name,
            target_requirement_id=target_requirement_id,
            arguments=arguments,
        )
        record = ToolCallRecord(
            tool_name=tool_name,
            target_requirement_id=target_requirement_id,
            argument_fingerprint=fingerprint,
            outcome=outcome,
        )
        return state.model_copy(update={"tool_call_history": (*state.tool_call_history, record)})

    @staticmethod
    def _validate_state_precondition(
        state: AgentState,
        tool_name: str,
        target_requirement_id: str | None,
    ) -> None:
        if tool_name in _GLOBAL_TOOL_PHASES:
            if target_requirement_id is not None:
                raise AgentToolCallNotAllowedError("Global tool cannot target a requirement")
            if state.phase is not _GLOBAL_TOOL_PHASES[tool_name]:
                raise AgentToolCallNotAllowedError("Tool is not allowed in this agent phase")
            return

        if target_requirement_id is None:
            raise AgentToolCallNotAllowedError("Requirement tool needs a target requirement")
        if state.phase is not AgentPhase.ANALYZING_REQUIREMENTS:
            raise AgentToolCallNotAllowedError("Tool is not allowed in this agent phase")
        progress = [
            item
            for item in state.requirement_progress
            if item.requirement_id == target_requirement_id
        ]
        if len(progress) != 1:
            raise AgentToolCallNotAllowedError("Target requirement is unknown")
        if progress[0].status is not _REQUIREMENT_TOOL_STATUSES[tool_name]:
            raise AgentToolCallNotAllowedError("Requirement is not in the required progress state")
