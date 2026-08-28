"""End-to-end orchestration of the existing core analysis services."""

from time import perf_counter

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
from application_agent.metrics import (
    ANALYSIS_DURATION_SECONDS,
    ANALYSIS_FAILURES_TOTAL,
    ANALYSIS_TOTAL,
)
from application_agent.observability import analysis_observation_scope, bound_context, get_logger
from application_agent.ports import RetrievalProvider
from application_agent.recommendation_service import RecommendationService
from application_agent.requirement_parser import RequirementParser
from application_agent.scoring import FitScorer

POSITIONING_STRATEGY_PENDING = (
    "Positionierungsstrategie noch nicht erzeugt; sie ist nicht Bestandteil des Core-Workflows."
)
logger = get_logger(__name__)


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
        started_at = perf_counter()
        ANALYSIS_TOTAL.inc()
        with bound_context(job_id=job_id), analysis_observation_scope() as observation:
            logger.info("analyze.started", source=source)
            try:
                report = self._analyze(
                    job_text=job_text,
                    profile=profile,
                    job_id=job_id,
                    source=source,
                )
            except Exception as error:
                duration_seconds = perf_counter() - started_at
                ANALYSIS_FAILURES_TOTAL.inc()
                ANALYSIS_DURATION_SECONDS.labels(status="failure").observe(duration_seconds)
                logger.error(
                    "analyze.failed",
                    error_type=type(error).__name__,
                    duration_ms=round(duration_seconds * 1000, 3),
                )
                raise
            duration_seconds = perf_counter() - started_at
            ANALYSIS_DURATION_SECONDS.labels(status="success").observe(duration_seconds)
            logger.info(
                "analyze.completed",
                status="succeeded",
                duration_ms=round(duration_seconds * 1000, 3),
                model_call_count=observation.model_call_count,
                embedding_call_count=observation.embedding_call_count,
                retry_count=observation.retry_count,
                total_score=report.fit_score.total_score,
                recommendation=report.recommendation.value,
                technical_score=report.fit_score.technical_score,
                experience_score=report.fit_score.experience_score,
                responsibility_score=report.fit_score.responsibility_score,
                preference_score=report.fit_score.preference_score,
                constraint_score=report.fit_score.constraint_score,
                human_review_count=sum(match.human_review_required for match in report.matches),
                human_review_categories=self._human_review_categories(report),
            )
            return report

    @staticmethod
    def _human_review_categories(report: JobFitReport) -> list[str]:
        reviewed_requirement_ids = {
            match.requirement_id for match in report.matches if match.human_review_required
        }
        return sorted(
            {
                requirement.category.value
                for requirement in report.job.parsed_requirements
                if requirement.requirement_id in reviewed_requirement_ids
            }
        )

    def _analyze(
        self,
        *,
        job_text: str,
        profile: CandidateProfile,
        job_id: str,
        source: str,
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
