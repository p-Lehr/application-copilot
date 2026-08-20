from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import DateTime, ForeignKey, String, UniqueConstraint, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from application_agent.adapters.persistence.database import Base
from application_agent.embedding import EVIDENCE_EMBEDDING_DIMENSIONS

if TYPE_CHECKING:
    from application_agent.adapters.persistence.models.evidence import EvidenceItemModel


class EvidenceEmbeddingModel(Base):
    __tablename__ = "evidence_embeddings"
    __table_args__ = (UniqueConstraint("evidence_item_id", "model_name"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    evidence_item_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("evidence_items.id", ondelete="CASCADE"),
        nullable=False,
    )
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding: Mapped[list[float]] = mapped_column(
        VECTOR(EVIDENCE_EMBEDDING_DIMENSIONS),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    evidence_item: Mapped[EvidenceItemModel] = relationship(back_populates="embeddings")
