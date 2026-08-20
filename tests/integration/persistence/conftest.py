import os
from collections.abc import Iterator
from uuid import uuid4

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.schema import CreateSchema, DropSchema

from application_agent.adapters.persistence.database import (
    Base,
    create_db_engine,
    create_session_factory,
)


@pytest.fixture(scope="module")
def persistence_engine() -> Iterator[Engine]:
    database_url = os.getenv("TEST_DATABASE_URL")
    if database_url is None:
        pytest.skip("TEST_DATABASE_URL is required for PostgreSQL integration tests")
    base_engine = create_db_engine(database_url)
    schema = f"test_persistence_{uuid4().hex}"
    with base_engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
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
def persistence_session_factory(
    persistence_engine: Engine,
) -> Iterator[sessionmaker[Session]]:
    factory = create_session_factory(persistence_engine)
    with factory.begin() as session:
        for table in reversed(Base.metadata.sorted_tables):
            session.execute(table.delete())
    yield factory
