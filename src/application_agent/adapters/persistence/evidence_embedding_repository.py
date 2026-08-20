from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.persistence.models import EvidenceEmbeddingModel, EvidenceItemModel
from application_agent.errors import (
    DatabaseUnavailableError,
    PersistenceError,
    ResourceNotFoundError,
)
from application_agent.ports import EvidenceEmbeddingRepository


class PostgreSQLEvidenceEmbeddingRepository(EvidenceEmbeddingRepository):
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def upsert(self, *, evidence_id: str, model_name: str, embedding: list[float]) -> None:
        try:
            with self._session_factory() as session, session.begin():
                internal_ids = session.scalars(
                    select(EvidenceItemModel.id).where(EvidenceItemModel.evidence_id == evidence_id)
                ).all()
                if not internal_ids:
                    raise ResourceNotFoundError(f"Unknown evidence {evidence_id}")
                if len(internal_ids) > 1:
                    raise PersistenceError(f"Evidence ID {evidence_id} is ambiguous")

                statement = insert(EvidenceEmbeddingModel).values(
                    evidence_item_id=internal_ids[0],
                    model_name=model_name,
                    embedding=embedding,
                )
                session.execute(
                    statement.on_conflict_do_update(
                        index_elements=["evidence_item_id", "model_name"],
                        set_={"embedding": statement.excluded.embedding},
                    )
                )
        except PersistenceError:
            raise
        except OperationalError as exc:
            raise DatabaseUnavailableError("Database is unavailable") from exc
        except SQLAlchemyError as exc:
            raise PersistenceError("Evidence embedding could not be persisted") from exc
