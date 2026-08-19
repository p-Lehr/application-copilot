import json

from sqlalchemy import select
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload, sessionmaker

from application_agent.adapters.persistence.models import JobModel, JobRequirementModel
from application_agent.domain.models import JobAdvertisement, JobRequirement
from application_agent.errors import DatabaseUnavailableError, PersistenceError
from application_agent.ports.job_repository import JobRepository


class PostgreSQLJobRepository(JobRepository):
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def save(self, job: JobAdvertisement) -> None:
        try:
            with self._session_factory() as session, session.begin():
                model = session.scalar(
                    select(JobModel)
                    .where(JobModel.job_id == job.job_id)
                    .options(selectinload(JobModel.requirements))
                )
                if model is None:
                    model = JobModel(job_id=job.job_id)
                    session.add(model)
                self._update_job_model(model, job)
                self._reconcile_requirements(model, job.parsed_requirements)
        except OperationalError as exc:
            raise DatabaseUnavailableError("Database is unavailable") from exc
        except SQLAlchemyError as exc:
            raise PersistenceError("Job advertisement could not be persisted") from exc

    def get_by_job_id(self, job_id: str) -> JobAdvertisement | None:
        try:
            with self._session_factory() as session:
                model = session.scalar(
                    select(JobModel)
                    .where(JobModel.job_id == job_id)
                    .options(selectinload(JobModel.requirements))
                )
                if model is None:
                    return None
                return self._job_to_domain(model)
        except OperationalError as exc:
            raise DatabaseUnavailableError("Database is unavailable") from exc
        except SQLAlchemyError as exc:
            raise PersistenceError("Job advertisement could not be loaded") from exc

    @staticmethod
    def _update_job_model(model: JobModel, job: JobAdvertisement) -> None:
        model.title = job.title
        model.company = job.company
        model.raw_text = job.raw_text
        model.source = job.source
        model.location = job.location
        model.employment_type = job.employment_type
        model.metadata_json = dict(job.metadata)

    @staticmethod
    def _requirement_to_model(requirement: JobRequirement) -> JobRequirementModel:
        model = JobRequirementModel(requirement_id=requirement.requirement_id)
        PostgreSQLJobRepository._update_requirement_model(model, requirement)
        return model

    @classmethod
    def _reconcile_requirements(cls, model: JobModel, requirements: list[JobRequirement]) -> None:
        existing = {item.requirement_id: item for item in model.requirements}
        incoming_ids = {item.requirement_id for item in requirements}
        model.requirements[:] = [
            item for item in model.requirements if item.requirement_id in incoming_ids
        ]
        for requirement in requirements:
            requirement_model = existing.get(requirement.requirement_id)
            if requirement_model is None:
                requirement_model = JobRequirementModel(requirement_id=requirement.requirement_id)
                model.requirements.append(requirement_model)
            cls._update_requirement_model(requirement_model, requirement)

    @staticmethod
    def _update_requirement_model(model: JobRequirementModel, requirement: JobRequirement) -> None:
        model.description = requirement.description
        model.normalized_name = requirement.normalized_name
        model.category = requirement.category.value
        model.obligation = requirement.obligation.value
        model.importance = requirement.importance
        model.source_text = requirement.source_text
        model.required_years = requirement.required_years
        model.mentioned_technologies = list(requirement.mentioned_technologies)
        model.constraints = list(requirement.constraints)
        model.ambiguity_notes = (
            json.dumps(requirement.ambiguity_notes, ensure_ascii=False)
            if requirement.ambiguity_notes
            else None
        )

    @classmethod
    def _job_to_domain(cls, model: JobModel) -> JobAdvertisement:
        return JobAdvertisement.model_validate(
            {
                "job_id": model.job_id,
                "title": model.title,
                "company": model.company,
                "raw_text": model.raw_text,
                "source": model.source,
                "location": model.location,
                "employment_type": model.employment_type,
                "parsed_requirements": [
                    cls._requirement_to_domain(requirement) for requirement in model.requirements
                ],
                "metadata": dict(model.metadata_json),
            }
        )

    @staticmethod
    def _requirement_to_domain(model: JobRequirementModel) -> JobRequirement:
        return JobRequirement.model_validate(
            {
                "requirement_id": model.requirement_id,
                "description": model.description,
                "normalized_name": model.normalized_name,
                "category": model.category,
                "obligation": model.obligation,
                "importance": model.importance,
                "source_text": model.source_text,
                "required_years": model.required_years,
                "mentioned_technologies": list(model.mentioned_technologies),
                "constraints": list(model.constraints),
                "ambiguity_notes": (
                    json.loads(model.ambiguity_notes) if model.ambiguity_notes else []
                ),
            }
        )


__all__ = ["PostgreSQLJobRepository"]
