from sqlalchemy import select
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload, sessionmaker

from application_agent.adapters.persistence.models import (
    AnalysisModel,
    AnalysisScoreModel,
    EvidenceItemModel,
    JobModel,
    JobRequirementModel,
    MatchEvidenceModel,
    ProfileModel,
    RequirementMatchModel,
)
from application_agent.domain.models import (
    FitScore,
    HardBlocker,
    JobFitReport,
    RequirementMatch,
    StoredAnalysis,
)
from application_agent.errors import (
    DatabaseUnavailableError,
    PersistenceError,
    ResourceNotFoundError,
)
from application_agent.ports.analysis_repository import AnalysisRepository


class PostgreSQLAnalysisRepository(AnalysisRepository):
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def save(self, *, analysis_id: str, profile_id: str, report: JobFitReport) -> None:
        try:
            with self._session_factory() as session, session.begin():
                if (
                    session.scalar(
                        select(AnalysisModel.id).where(AnalysisModel.analysis_id == analysis_id)
                    )
                    is not None
                ):
                    raise PersistenceError(f"Analysis {analysis_id} already exists")
                job = session.scalar(
                    select(JobModel)
                    .where(JobModel.job_id == report.job.job_id)
                    .options(selectinload(JobModel.requirements))
                )
                profile = session.scalar(
                    select(ProfileModel)
                    .where(ProfileModel.profile_id == profile_id)
                    .options(selectinload(ProfileModel.evidence_items))
                )
                if job is None:
                    raise ResourceNotFoundError(f"Unknown job {report.job.job_id}")
                if profile is None:
                    raise ResourceNotFoundError(f"Unknown profile {profile_id}")

                requirements = {item.requirement_id: item for item in job.requirements}
                evidence = {item.evidence_id: item for item in profile.evidence_items}
                analysis = AnalysisModel(
                    analysis_id=analysis_id,
                    job=job,
                    profile=profile,
                    recommendation=report.recommendation.value,
                    metadata_json=report.model_dump(mode="json")["metadata"],
                    score=self._score_to_model(report.fit_score),
                )
                analysis.matches = [
                    self._match_to_model(match, requirements, evidence) for match in report.matches
                ]
                session.add(analysis)
        except PersistenceError:
            raise
        except OperationalError as exc:
            raise DatabaseUnavailableError("Database is unavailable") from exc
        except SQLAlchemyError as exc:
            raise PersistenceError("Analysis could not be persisted") from exc

    def get_by_analysis_id(self, analysis_id: str) -> StoredAnalysis | None:
        try:
            with self._session_factory() as session:
                model = session.scalar(
                    select(AnalysisModel)
                    .where(AnalysisModel.analysis_id == analysis_id)
                    .options(
                        selectinload(AnalysisModel.job),
                        selectinload(AnalysisModel.profile),
                        selectinload(AnalysisModel.score),
                        selectinload(AnalysisModel.matches).selectinload(
                            RequirementMatchModel.requirement
                        ),
                        selectinload(AnalysisModel.matches)
                        .selectinload(RequirementMatchModel.evidence_links)
                        .selectinload(MatchEvidenceModel.evidence),
                    )
                )
                return self._to_domain(model) if model is not None else None
        except OperationalError as exc:
            raise DatabaseUnavailableError("Database is unavailable") from exc
        except SQLAlchemyError as exc:
            raise PersistenceError("Analysis could not be loaded") from exc

    @staticmethod
    def _score_to_model(score: FitScore) -> AnalysisScoreModel:
        return AnalysisScoreModel(
            total_score=score.total_score,
            technical_score=score.technical_score,
            experience_score=score.experience_score,
            responsibility_score=score.responsibility_score,
            preference_score=score.preference_score,
            constraint_score=score.constraint_score,
            calculation_details=dict(score.calculation_details),
        )

    @staticmethod
    def _match_to_model(
        match: RequirementMatch,
        requirements: dict[str, JobRequirementModel],
        evidence: dict[str, EvidenceItemModel],
    ) -> RequirementMatchModel:
        requirement = requirements.get(match.requirement_id)
        if requirement is None:
            raise ResourceNotFoundError(f"Unknown requirement {match.requirement_id}")
        unknown_evidence = [item for item in match.evidence_ids if item not in evidence]
        if unknown_evidence:
            raise ResourceNotFoundError(f"Unknown evidence {unknown_evidence[0]}")
        model = RequirementMatchModel(
            requirement=requirement,
            status=match.status.value,
            confidence=match.confidence,
            explanation=match.explanation,
            transfer_reasoning=match.transfer_reasoning,
            human_review_required=match.human_review_required,
            warnings=list(match.warnings),
        )
        model.evidence_links = [
            MatchEvidenceModel(evidence=evidence[evidence_id]) for evidence_id in match.evidence_ids
        ]
        return model

    @classmethod
    def _to_domain(cls, model: AnalysisModel) -> StoredAnalysis:
        if model.score is None:
            raise PersistenceError(f"Analysis {model.analysis_id} has no score")
        blocker_data = model.metadata_json.get("confirmed_hard_blockers", [])
        hard_blockers = (
            [HardBlocker.model_validate(item) for item in blocker_data]
            if isinstance(blocker_data, list)
            else []
        )
        return StoredAnalysis.model_validate(
            {
                "analysis_id": model.analysis_id,
                "job_id": model.job.job_id,
                "profile_id": model.profile.profile_id,
                "recommendation": model.recommendation,
                "fit_score": {
                    "total_score": model.score.total_score,
                    "technical_score": model.score.technical_score,
                    "experience_score": model.score.experience_score,
                    "responsibility_score": model.score.responsibility_score,
                    "preference_score": model.score.preference_score,
                    "constraint_score": model.score.constraint_score,
                    "hard_blockers": hard_blockers,
                    "calculation_details": model.score.calculation_details,
                },
                "matches": [
                    {
                        "requirement_id": match.requirement.requirement_id,
                        "status": match.status,
                        "evidence_ids": [
                            link.evidence.evidence_id for link in match.evidence_links
                        ],
                        "confidence": match.confidence,
                        "explanation": match.explanation,
                        "transfer_reasoning": match.transfer_reasoning,
                        "human_review_required": match.human_review_required,
                        "warnings": match.warnings,
                    }
                    for match in model.matches
                ],
                "metadata": model.metadata_json,
                "created_at": model.created_at,
            }
        )
