from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import CheckConstraint, Float, ForeignKey, String, Text, UniqueConstraint, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from application_agent.adapters.persistence.database import Base

if TYPE_CHECKING:
    from application_agent.adapters.persistence.models.job import JobModel
    from application_agent.adapters.persistence.models.matching import RequirementMatchModel


class JobRequirementModel(Base):
    __tablename__ = "job_requirements"
    __table_args__ = (
        UniqueConstraint("job_id", "requirement_id"),
        CheckConstraint(
            "importance >= 0 AND importance <= 1", name="ck_job_requirements_importance"
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    job_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False
    )
    requirement_id: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(100), nullable=False)
    obligation: Mapped[str] = mapped_column(String(100), nullable=False)
    importance: Mapped[float] = mapped_column(Float, nullable=False)
    source_text: Mapped[str] = mapped_column(Text, nullable=False)
    required_years: Mapped[float | None] = mapped_column(Float, nullable=True)
    mentioned_technologies: Mapped[list[object]] = mapped_column(
        JSONB, nullable=False, default=list
    )
    constraints: Mapped[list[object]] = mapped_column(JSONB, nullable=False, default=list)
    ambiguity_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    job: Mapped[JobModel] = relationship(back_populates="requirements")
    matches: Mapped[list[RequirementMatchModel]] = relationship(
        back_populates="requirement",
    )
