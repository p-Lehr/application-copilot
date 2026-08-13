"""End-to-end orchestration of the existing core analysis services."""

from application_agent.claim_validator import ClaimValidator
from application_agent.domain.enums import ClaimValidationResult
from application_agent.domain.models import (
    CandidateProfile,
    ClaimValidation,
    JobFitReport,
    RequirementMatch,
)
from application_agent.errors import NoRequirementsExtractedError, RejectedClaimError
from application_agent.evidence_matcher import EvidenceMatcher
from application_agent.hard_blockers import HardBlockerEvaluator
from application_agent.ports import RetrievalProvider
from application_agent.recommendation_service import RecommendationService
from application_agent.requirement_parser import RequirementParser
from application_agent.scoring import FitScorer

POSITIONING_STRATEGY_PENDING = (
    "Positionierungsstrategie noch nicht erzeugt; sie ist nicht Bestandteil des Core-Workflows."
)


class AnalyzeJobUseCase:
    """Compose parsing, retrieval, matching, validation, scoring, and recommendation."""

    def __init__(
        self,
        requirement_parser: RequirementParser,
        retrieval_provider: RetrievalProvider,
        evidence_matcher: EvidenceMatcher,
        claim_validator: ClaimValidator,
        fit_scorer: FitScorer,
        hard_blocker_evaluator: HardBlockerEvaluator,
        recommendation_service: RecommendationService,
    ) -> None:
        self._requirement_parser = requirement_parser
        self._retrieval_provider = retrieval_provider
        self._evidence_matcher = evidence_matcher
        self._claim_validator = claim_validator
        self._fit_scorer = fit_scorer
        self._hard_blocker_evaluator = hard_blocker_evaluator
        self._recommendation_service = recommendation_service

    def analyze(
        self,
        *,
        job_text: str,
        profile: CandidateProfile,
        job_id: str = "parsed_job",
        source: str = "provided_text",
    ) -> JobFitReport:
        job = self._requirement_parser.parse(job_text, job_id=job_id, source=source)
        if not job.parsed_requirements:
            raise NoRequirementsExtractedError(
                f"No requirements were extracted for job {job.job_id}"
            )

        validated_matches: list[RequirementMatch] = []
        claim_validations: list[ClaimValidation] = []
        for requirement in job.parsed_requirements:
            candidates = self._retrieval_provider.retrieve(requirement, profile, top_k=5)
            match = self._evidence_matcher.match(requirement, candidates, profile)
            validation = self._claim_validator.validate(match, profile)
            claim_validations.append(validation)
            if validation.result is ClaimValidationResult.REJECTED:
                reasons = "; ".join(validation.reasons)
                raise RejectedClaimError(
                    f"Claim for requirement {requirement.requirement_id} was rejected: {reasons}"
                )
            if validation.result is ClaimValidationResult.HUMAN_REVIEW_REQUIRED:
                match = match.model_copy(update={"human_review_required": True})
            validated_matches.append(match)

        fit_score = self._fit_scorer.score(job.parsed_requirements, validated_matches)
        hard_blockers = self._hard_blocker_evaluator.evaluate(
            job.parsed_requirements, validated_matches, profile
        )
        confirmed_blockers = [blocker for blocker in hard_blockers if blocker.confirmed]
        unresolved_blockers = [blocker for blocker in hard_blockers if not blocker.confirmed]
        fit_score = fit_score.model_copy(update={"hard_blockers": confirmed_blockers})
        decision = self._recommendation_service.recommend(
            fit_score, hard_blockers, validated_matches
        )

        human_review_ids = [
            match.requirement_id for match in validated_matches if match.human_review_required
        ]
        return JobFitReport(
            job=job,
            matches=validated_matches,
            fit_score=fit_score,
            strengths=[],
            gaps=[],
            risks=[blocker.reason for blocker in hard_blockers],
            unsupported_claims=[],
            recommendation=decision.recommendation,
            positioning_strategy=POSITIONING_STRATEGY_PENDING,
            interview_topics=[],
            metadata={
                "claim_validations": [
                    validation.model_dump(mode="json") for validation in claim_validations
                ],
                "hard_blockers": [blocker.model_dump(mode="json") for blocker in hard_blockers],
                "confirmed_hard_blockers": [
                    blocker.model_dump(mode="json") for blocker in confirmed_blockers
                ],
                "unresolved_hard_blockers": [
                    blocker.model_dump(mode="json") for blocker in unresolved_blockers
                ],
                "recommendation_reasons": list(decision.reasons),
                "must_coverage": decision.must_coverage,
                "human_review_required": bool(human_review_ids),
                "human_review_requirement_ids": human_review_ids,
                "report_generation_pending": True,
            },
        )
