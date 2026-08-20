from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import ForeignKey, String, Text, UniqueConstraint, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from application_agent.adapters.persistence.database import Base

if TYPE_CHECKING:
    from application_agent.adapters.persistence.models.embedding import EvidenceEmbeddingModel
    from application_agent.adapters.persistence.models.matching import MatchEvidenceModel
    from application_agent.adapters.persistence.models.profile import ProfileModel


class EvidenceItemModel(Base):
    __tablename__ = "evidence_items"
    __table_args__ = (UniqueConstraint("profile_id", "evidence_id"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    profile_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("profiles.id"), nullable=False
    )
    evidence_id: Mapped[str] = mapped_column(String(255), nullable=False)
    claim: Mapped[str] = mapped_column(Text, nullable=False)
    context: Mapped[str | None] = mapped_column(Text, nullable=True)
    organization: Mapped[str | None] = mapped_column(String(255), nullable=True)
    project: Mapped[str | None] = mapped_column(String(255), nullable=True)
    period: Mapped[str | None] = mapped_column(String(255), nullable=True)
    technologies: Mapped[list[object]] = mapped_column(JSONB, nullable=False, default=list)
    responsibilities: Mapped[list[object]] = mapped_column(JSONB, nullable=False, default=list)
    measurable_result: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_reference: Mapped[str] = mapped_column(String(512), nullable=False)
    verification_status: Mapped[str] = mapped_column(String(100), nullable=False)

    profile: Mapped[ProfileModel] = relationship(back_populates="evidence_items")
    match_links: Mapped[list[MatchEvidenceModel]] = relationship(
        back_populates="evidence",
        passive_deletes=True,
    )
    embeddings: Mapped[list[EvidenceEmbeddingModel]] = relationship(
        back_populates="evidence_item",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
