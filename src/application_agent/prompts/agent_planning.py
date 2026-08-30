"""Versioned prompt for selecting one locally referenced agent action."""

import json

from pydantic import BaseModel, ConfigDict

from application_agent.domain.enums import (
    AgentPhase,
    RequirementCategory,
    RequirementObligation,
)
from application_agent.domain.models.types import NonEmptyStr, Ratio

PROMPT_VERSION = "agent-planning-v1"


class PlannerPromptAction(BaseModel):
    """Safe action metadata visible to the planner model."""

    model_config = ConfigDict(frozen=True)

    action_ref: NonEmptyStr
    tool_name: NonEmptyStr
    requirement_category: RequirementCategory | None = None
    requirement_obligation: RequirementObligation | None = None
    requirement_importance: Ratio | None = None
    requirement_normalized_name: NonEmptyStr | None = None


AGENT_PLANNING_SYSTEM_PROMPT = """
Du wählst genau einen nächsten Arbeitsschritt aus einer von Python kontrollierten Allowlist.

Verbindliche Regeln:
1. Wähle genau einen der angebotenen action_ref-Werte.
2. Erfinde keine Action und keinen Tool-Namen.
3. Erzeuge keine Tool-Argumente und keine Requirement-ID.
4. Setze keine Workflow-Phase und entscheide nicht über Abschlussbedingungen.
5. Verändere keine Retry-, Repeat-, Limit- oder sonstigen Guardrail-Regeln.
6. Entscheide nicht über Scoring, Recommendation oder fachliche Tool-Ergebnisse.
7. Alle angebotenen Actions sind grundsätzlich zulässige nächste Arbeitsschritte.
8. Bevorzuge das Fortsetzen bereits begonnener Requirements gegenüber dem unnötigen Öffnen
   vieler paralleler Requirement-Pfade.
9. Sind mehrere neue Requirements offen, dürfen stärkere Verpflichtungsgrade wie MUST
   bevorzugt werden.
10. Antworte ausschließlich entsprechend dem angeforderten strukturierten Output-Schema.
""".strip()


def build_agent_planning_user_prompt(
    phase: AgentPhase,
    actions: list[PlannerPromptAction],
) -> str:
    payload = {
        "prompt_version": PROMPT_VERSION,
        "agent_phase": phase.value,
        "available_actions": [action.model_dump(mode="json") for action in actions],
    }
    return "Wähle die nächste Action:\n" + json.dumps(payload, ensure_ascii=False, sort_keys=True)
