import os
from collections.abc import Iterator
from uuid import uuid4

import pytest
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.schema import CreateSchema, DropSchema

from application_agent.adapters.persistence.database import (
    Base,
    create_db_engine,
    create_session_factory,
)
from application_agent.adapters.persistence.job_repository import PostgreSQLJobRepository
from application_agent.adapters.persistence.models import JobModel, JobRequirementModel
from application_agent.domain.enums import RequirementCategory, RequirementObligation
from application_agent.domain.models import JobAdvertisement, JobRequirement
from application_agent.errors import PersistenceError


@pytest.fixture(scope="module")
def engine() -> Iterator[Engine]:
    database_url = os.getenv("TEST_DATABASE_URL")
    if database_url is None:
        pytest.skip("TEST_DATABASE_URL is required for PostgreSQL integration tests")

    base_engine = create_db_engine(database_url)
    schema = f"test_job_repository_{uuid4().hex}"
    with base_engine.begin() as connection:
        connection.execute(CreateSchema(schema))
    engine = base_engine.execution_options(schema_translate_map={None: schema})
    Base.metadata.create_all(engine)
    try:
        yield engine
    finally:
        Base.metadata.drop_all(engine)
        with base_engine.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True))
        engine.dispose()
        base_engine.dispose()


@pytest.fixture
def session_factory(engine: Engine) -> Iterator[sessionmaker[Session]]:
    factory = create_session_factory(engine)
    with factory.begin() as session:
        for table in reversed(Base.metadata.sorted_tables):
            session.execute(table.delete())
    yield factory


@pytest.fixture
def repository(session_factory: sessionmaker[Session]) -> PostgreSQLJobRepository:
    return PostgreSQLJobRepository(session_factory)


def make_requirement(requirement_id: str) -> JobRequirement:
    return JobRequirement(
        requirement_id=requirement_id,
        description=f"Description {requirement_id}",
        normalized_name=f"requirement {requirement_id}",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text=f"Source {requirement_id}",
        required_years=2.5,
        mentioned_technologies=["Python", "PostgreSQL"],
        constraints=["production experience"],
        ambiguity_notes=["Exact scope unclear"],
    )


def make_job(*requirements: JobRequirement, job_id: str | None = None) -> JobAdvertisement:
    return JobAdvertisement(
        job_id=job_id or f"job-{uuid4()}",
        title="Data Engineer",
        company="Example GmbH",
        raw_text="A complete job advertisement",
        source="integration-test",
        location="Berlin",
        employment_type="full-time",
        parsed_requirements=list(requirements),
        metadata={"language": "de", "tags": ["data"]},
    )


def test_save_and_load_job_with_requirements(repository: PostgreSQLJobRepository) -> None:
    job = make_job(make_requirement("req-1"), make_requirement("req-2"))

    repository.save(job)

    assert repository.get_by_job_id(job.job_id) == job


def test_unknown_job_id_returns_none(repository: PostgreSQLJobRepository) -> None:
    assert repository.get_by_job_id("unknown-job") is None


def test_same_job_id_updates_without_duplicate(
    repository: PostgreSQLJobRepository,
    session_factory: sessionmaker[Session],
) -> None:
    job = make_job(make_requirement("old"))
    repository.save(job)
    updated_requirement = make_requirement("old").model_copy(
        update={"description": "Updated description"}
    )
    updated = job.model_copy(
        update={
            "title": "Senior Data Engineer",
            "parsed_requirements": [updated_requirement],
        }
    )

    repository.save(updated)

    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(JobModel)) == 1
        assert session.scalar(select(func.count()).select_from(JobRequirementModel)) == 1
    assert repository.get_by_job_id(job.job_id) == updated


def test_failed_save_rolls_back_job_and_requirements(
    repository: PostgreSQLJobRepository,
    session_factory: sessionmaker[Session],
) -> None:
    duplicate_id = "duplicate"
    job = make_job(make_requirement(duplicate_id), make_requirement(duplicate_id))

    with pytest.raises(PersistenceError):
        repository.save(job)

    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(JobModel)) == 0
        assert session.scalar(select(func.count()).select_from(JobRequirementModel)) == 0
