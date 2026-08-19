from sqlalchemy import select
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload, sessionmaker

from application_agent.adapters.persistence.models import EvidenceItemModel, ProfileModel
from application_agent.domain.models import CandidateProfile, ExperienceEvidence
from application_agent.errors import DatabaseUnavailableError, PersistenceError
from application_agent.ports.profile_repository import ProfileRepository


class PostgreSQLProfileRepository(ProfileRepository):
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def save(self, profile: CandidateProfile) -> None:
        try:
            with self._session_factory() as session, session.begin():
                model = session.scalar(
                    select(ProfileModel)
                    .where(ProfileModel.profile_id == profile.profile_id)
                    .options(selectinload(ProfileModel.evidence_items))
                )
                if model is None:
                    model = ProfileModel(profile_id=profile.profile_id)
                    session.add(model)

                self._update_profile(model, profile)
                self._reconcile_evidence(model, profile.evidence_items)
        except OperationalError as exc:
            raise DatabaseUnavailableError("Database is unavailable") from exc
        except SQLAlchemyError as exc:
            raise PersistenceError("Candidate profile could not be persisted") from exc

    def get_by_profile_id(self, profile_id: str) -> CandidateProfile | None:
        try:
            with self._session_factory() as session:
                model = session.scalar(
                    select(ProfileModel)
                    .where(ProfileModel.profile_id == profile_id)
                    .options(selectinload(ProfileModel.evidence_items))
                )
                return self._to_domain(model) if model is not None else None
        except OperationalError as exc:
            raise DatabaseUnavailableError("Database is unavailable") from exc
        except SQLAlchemyError as exc:
            raise PersistenceError("Candidate profile could not be loaded") from exc

    @staticmethod
    def _update_profile(model: ProfileModel, profile: CandidateProfile) -> None:
        model.summary = profile.summary
        model.role_preferences = profile.role_preferences.model_dump(mode="json")
        model.skills = [skill.model_dump(mode="json") for skill in profile.skills]
        model.work_experiences = list(profile.work_experiences)
        model.projects = list(profile.projects)
        model.education = list(profile.education)
        model.certifications = list(profile.certifications)
        model.constraints = dict(profile.constraints)

    @classmethod
    def _reconcile_evidence(
        cls, model: ProfileModel, evidence_items: list[ExperienceEvidence]
    ) -> None:
        existing = {item.evidence_id: item for item in model.evidence_items}
        incoming_ids = {item.evidence_id for item in evidence_items}
        model.evidence_items[:] = [
            item for item in model.evidence_items if item.evidence_id in incoming_ids
        ]
        for evidence in evidence_items:
            evidence_model = existing.get(evidence.evidence_id)
            if evidence_model is None:
                evidence_model = EvidenceItemModel(evidence_id=evidence.evidence_id)
                model.evidence_items.append(evidence_model)
            cls._update_evidence(evidence_model, evidence)

    @staticmethod
    def _update_evidence(model: EvidenceItemModel, evidence: ExperienceEvidence) -> None:
        model.claim = evidence.claim
        model.context = evidence.context
        model.organization = evidence.organization
        model.project = evidence.project
        model.period = evidence.period
        model.technologies = list(evidence.technologies)
        model.responsibilities = list(evidence.responsibilities)
        model.measurable_result = evidence.measurable_result
        model.source_reference = evidence.source_reference
        model.verification_status = evidence.verification_status.value

    @staticmethod
    def _to_domain(model: ProfileModel) -> CandidateProfile:
        return CandidateProfile.model_validate(
            {
                "profile_id": model.profile_id,
                "summary": model.summary,
                "role_preferences": model.role_preferences,
                "skills": model.skills,
                "work_experiences": model.work_experiences,
                "projects": model.projects,
                "education": model.education,
                "certifications": model.certifications,
                "constraints": model.constraints,
                "evidence_items": [
                    {
                        "evidence_id": item.evidence_id,
                        "claim": item.claim,
                        "context": item.context,
                        "organization": item.organization,
                        "project": item.project,
                        "period": item.period,
                        "technologies": item.technologies,
                        "responsibilities": item.responsibilities,
                        "measurable_result": item.measurable_result,
                        "source_reference": item.source_reference,
                        "verification_status": item.verification_status,
                    }
                    for item in model.evidence_items
                ],
            }
        )
