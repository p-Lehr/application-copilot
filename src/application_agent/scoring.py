"""Fully deterministic and reconstructable fit scoring baseline V1."""

from application_agent.domain.enums import (
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import FitScore, JobRequirement, RequirementMatch
from application_agent.errors import FitScoringValidationError

STATUS_FACTORS: dict[VerificationStatus, float] = {
    VerificationStatus.VERIFIED: 1.0,
    VerificationStatus.PARTIALLY_VERIFIED: 0.65,
    VerificationStatus.INFERRED: 0.35,
    VerificationStatus.UNSUPPORTED: 0.0,
    VerificationStatus.CONFLICTING: 0.0,
}

COMPONENT_WEIGHTS: dict[str, float] = {
    "technical": 0.30,
    "experience": 0.25,
    "responsibility": 0.25,
    "preference": 0.10,
    "constraint": 0.10,
}

CATEGORY_COMPONENT: dict[RequirementCategory, str] = {
    RequirementCategory.TECHNOLOGY: "technical",
    RequirementCategory.DOMAIN_KNOWLEDGE: "technical",
    RequirementCategory.EDUCATION: "technical",
    RequirementCategory.EXPERIENCE: "experience",
    RequirementCategory.RESPONSIBILITY: "responsibility",
    RequirementCategory.SENIORITY: "responsibility",
    RequirementCategory.SOFT_SKILL: "responsibility",
    RequirementCategory.LANGUAGE: "constraint",
    RequirementCategory.LOCATION: "constraint",
    RequirementCategory.TRAVEL: "constraint",
    RequirementCategory.EMPLOYMENT_CONDITION: "constraint",
}


class FitScorer:
    """Calculate component and total scores without LLM or free-text inference."""

    def score(
        self,
        requirements: list[JobRequirement],
        matches: list[RequirementMatch],
    ) -> FitScore:
        requirements_by_id = {item.requirement_id: item for item in requirements}
        if len(requirements_by_id) != len(requirements):
            raise FitScoringValidationError("Requirement IDs must be unique")
        matches_by_id = {item.requirement_id: item for item in matches}
        if len(matches_by_id) != len(matches):
            raise FitScoringValidationError("At most one match per requirement is allowed")
        unknown = sorted(matches_by_id.keys() - requirements_by_id.keys())
        if unknown:
            raise FitScoringValidationError("Unknown requirement IDs: " + ", ".join(unknown))
        missing = sorted(requirements_by_id.keys() - matches_by_id.keys())
        if missing:
            raise FitScoringValidationError(
                "Missing matches for requirements: " + ", ".join(missing)
            )

        possible = {component: 0.0 for component in COMPONENT_WEIGHTS}
        achieved = {component: 0.0 for component in COMPONENT_WEIGHTS}
        requirement_details: list[dict[str, object]] = []
        must_possible = 0.0
        must_achieved = 0.0

        for requirement in requirements:
            component = CATEGORY_COMPONENT[requirement.category]
            match = matches_by_id[requirement.requirement_id]
            factor = STATUS_FACTORS[match.status]
            weighted_possible = float(requirement.importance)
            weighted_achieved = weighted_possible * factor
            possible[component] += weighted_possible
            achieved[component] += weighted_achieved
            if requirement.obligation is RequirementObligation.MUST:
                must_possible += weighted_possible
                must_achieved += weighted_achieved
            requirement_details.append(
                {
                    "requirement_id": requirement.requirement_id,
                    "category": requirement.category.value,
                    "component": component,
                    "importance": float(requirement.importance),
                    "match_status": match.status.value,
                    "status_factor": factor,
                    "weighted_possible": weighted_possible,
                    "weighted_achieved": weighted_achieved,
                }
            )

        raw_component_scores = {
            component: achieved[component] / possible[component] * 100
            if possible[component]
            else 0.0
            for component in COMPONENT_WEIGHTS
        }
        active = [component for component in COMPONENT_WEIGHTS if possible[component] > 0]
        active_weight_total = sum(COMPONENT_WEIGHTS[component] for component in active)
        normalized_weights = {
            component: COMPONENT_WEIGHTS[component] / active_weight_total for component in active
        }
        contributions = {
            component: raw_component_scores[component] * normalized_weights[component]
            for component in active
        }
        total_score = sum(contributions.values())
        must_coverage = must_achieved / must_possible * 100 if must_possible else 100.0
        details: dict[str, object] = {
            "baseline": "v1",
            "core_component_decision": (
                "No sixth core component; JobRequirement.importance already weights core/MUST "
                "requirements and avoids double weighting."
            ),
            "preference_mapping_decision": (
                "No requirement category maps to preference without structured linkage to "
                "CandidateProfile.role_preferences; the component is inactive."
            ),
            "requirements": requirement_details,
            "configured_component_weights": dict(COMPONENT_WEIGHTS),
            "active_components": active,
            "renormalized_weights": normalized_weights,
            "component_scores_unrounded": raw_component_scores,
            "component_contributions": contributions,
            "total_score_unrounded": total_score,
            "total_score_formula": "sum(component_score * renormalized_weight)",
            "must_possible_weight": must_possible,
            "must_achieved_weight": must_achieved,
            "must_coverage": round(must_coverage, 2),
        }
        return FitScore(
            total_score=round(total_score, 2),
            technical_score=round(raw_component_scores["technical"], 2),
            experience_score=round(raw_component_scores["experience"], 2),
            responsibility_score=round(raw_component_scores["responsibility"], 2),
            preference_score=round(raw_component_scores["preference"], 2),
            constraint_score=round(raw_component_scores["constraint"], 2),
            calculation_details=details,
        )


def must_coverage(score: FitScore) -> float:
    """Read the reconstructable MUST coverage produced by FitScorer."""

    value = score.calculation_details.get("must_coverage")
    if not isinstance(value, int | float):
        raise FitScoringValidationError("FitScore has no numeric must_coverage detail")
    return float(value)
