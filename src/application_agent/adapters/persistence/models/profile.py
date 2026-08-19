from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import DateTime, String, Text, Uuid, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from application_agent.adapters.persistence.database import Base

if TYPE_CHECKING:
    from application_agent.adapters.persistence.models.analysis import AnalysisModel
    from application_agent.adapters.persistence.models.evidence import EvidenceItemModel


class ProfileModel(Base):
    __tablename__ = "profiles"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    profile_id: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    role_preferences: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False, default=dict)
    skills: Mapped[list[object]] = mapped_column(JSONB, nullable=False, default=list)
    work_experiences: Mapped[list[object]] = mapped_column(JSONB, nullable=False, default=list)
    projects: Mapped[list[object]] = mapped_column(JSONB, nullable=False, default=list)
    education: Mapped[list[object]] = mapped_column(JSONB, nullable=False, default=list)
    certifications: Mapped[list[object]] = mapped_column(JSONB, nullable=False, default=list)
    constraints: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    evidence_items: Mapped[list[EvidenceItemModel]] = relationship(
        back_populates="profile",
        cascade="all, delete-orphan",
    )
    analyses: Mapped[list[AnalysisModel]] = relationship(
        back_populates="profile",
        passive_deletes=True,
    )
