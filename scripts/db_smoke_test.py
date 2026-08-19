from sqlalchemy import select

from application_agent.adapters.persistence.database import (
    create_db_engine,
    create_session_factory,
)
from application_agent.adapters.persistence.models import JobModel
from application_agent.config import Settings


def main() -> None:
    settings = Settings()

    if settings.database_url is None:
        raise RuntimeError("DATABASE_URL is required for the database smoke test.")

    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    test_job_id = "db_smoke_test_01"

    with session_factory() as session:
        existing_job = session.scalar(select(JobModel).where(JobModel.job_id == test_job_id))

        if existing_job is not None:
            session.delete(existing_job)
            session.commit()

        job = JobModel(
            job_id=test_job_id,
            title="Database Smoke Test",
            company="Local Test",
            raw_text="Temporary job created to verify PostgreSQL persistence.",
            source="db_smoke_test",
            location="Local",
            employment_type="TEST",
            metadata_json={"purpose": "database_smoke_test"},
        )

        session.add(job)
        session.commit()

        stored_job = session.scalar(select(JobModel).where(JobModel.job_id == test_job_id))

        if stored_job is None:
            raise RuntimeError("Job was not persisted.")

        print("Database smoke test successful")
        print(f"id: {stored_job.id}")
        print(f"job_id: {stored_job.job_id}")
        print(f"title: {stored_job.title}")

        session.delete(stored_job)
        session.commit()


if __name__ == "__main__":
    main()
