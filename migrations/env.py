from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from application_agent.adapters.persistence.database import Base
from application_agent.adapters.persistence.models import JobModel  # noqa: F401
from application_agent.config import Settings

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)


settings = Settings()

if settings.database_url is None:
    raise RuntimeError("DATABASE_URL is required for Alembic migrations.")

database_url = settings.database_url

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    configuration = config.get_section(config.config_ini_section) or {}
    configuration["sqlalchemy.url"] = database_url

    connectable = engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
