"""Tool adapter for the existing deterministic fit scorer."""

from typing import Protocol

from pydantic import BaseModel

from application_agent.domain.models import FitScore, JobRequirement, RequirementMatch


class FitScoringService(Protocol):
    """Narrow dependency required by the tool adapter."""

    def score(
        self,
        requirements: list[JobRequirement],
        matches: list[RequirementMatch],
    ) -> FitScore: ...


class CalculateFitScoreInput(BaseModel):
    requirements: list[JobRequirement]
    matches: list[RequirementMatch]


class CalculateFitScoreOutput(BaseModel):
    fit_score: FitScore


class CalculateFitScoreTool:
    """Validate the tool boundary and delegate all scoring to FitScorer."""

    name = "calculate_fit_score"
    description = "Calculate a deterministic fit score for requirements and matches."
    input_model = CalculateFitScoreInput
    output_model = CalculateFitScoreOutput

    def __init__(self, fit_scorer: FitScoringService) -> None:
        self._fit_scorer = fit_scorer

    def execute(self, tool_input: CalculateFitScoreInput) -> CalculateFitScoreOutput:
        score = self._fit_scorer.score(tool_input.requirements, tool_input.matches)
        return self.output_model(fit_score=score)
