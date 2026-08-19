from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Float,
    ForeignKey,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from application_agent.adapters.persistence.database import Base

if TYPE_CHECKING:
    from application_agent.adapters.persistence.models.analysis import AnalysisModel
    from application_agent.adapters.persistence.models.evidence import EvidenceItemModel
    from application_agent.adapters.persistence.models.requirement import JobRequirementModel


class RequirementMatchModel(Base):
    __tablename__ = "requirement_matches"
    __table_args__ = (
        UniqueConstraint("analysis_id", "requirement_id"),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1", name="ck_requirement_matches_confidence"
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    analysis_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False
    )
    requirement_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("job_requirements.id"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(100), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    transfer_reasoning: Mapped[str | None] = mapped_column(Text, nullable=True)
    human_review_required: Mapped[bool] = mapped_column(Boolean, nullable=False)
    warnings: Mapped[list[object]] = mapped_column(JSONB, nullable=False, default=list)

    analysis: Mapped[AnalysisModel] = relationship(back_populates="matches")
    requirement: Mapped[JobRequirementModel] = relationship(back_populates="matches")
    evidence_links: Mapped[list[MatchEvidenceModel]] = relationship(
        back_populates="match",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class MatchEvidenceModel(Base):
    __tablename__ = "match_evidence"

    match_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("requirement_matches.id", ondelete="CASCADE"),
        primary_key=True,
    )
    evidence_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("evidence_items.id", ondelete="RESTRICT"),
        primary_key=True,
    )

    match: Mapped[RequirementMatchModel] = relationship(back_populates="evidence_links")
    evidence: Mapped[EvidenceItemModel] = relationship(back_populates="match_links")
