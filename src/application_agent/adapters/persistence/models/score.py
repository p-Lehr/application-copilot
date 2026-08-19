from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import CheckConstraint, Float, ForeignKey, UniqueConstraint, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from application_agent.adapters.persistence.database import Base

if TYPE_CHECKING:
    from application_agent.adapters.persistence.models.analysis import AnalysisModel


class AnalysisScoreModel(Base):
    __tablename__ = "analysis_scores"
    __table_args__ = (
        UniqueConstraint("analysis_id"),
        CheckConstraint("total_score BETWEEN 0 AND 100", name="ck_analysis_scores_total"),
        CheckConstraint("technical_score BETWEEN 0 AND 100", name="ck_analysis_scores_technical"),
        CheckConstraint("experience_score BETWEEN 0 AND 100", name="ck_analysis_scores_experience"),
        CheckConstraint(
            "responsibility_score BETWEEN 0 AND 100", name="ck_analysis_scores_responsibility"
        ),
        CheckConstraint("preference_score BETWEEN 0 AND 100", name="ck_analysis_scores_preference"),
        CheckConstraint("constraint_score BETWEEN 0 AND 100", name="ck_analysis_scores_constraint"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    analysis_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False
    )
    total_score: Mapped[float] = mapped_column(Float, nullable=False)
    technical_score: Mapped[float] = mapped_column(Float, nullable=False)
    experience_score: Mapped[float] = mapped_column(Float, nullable=False)
    responsibility_score: Mapped[float] = mapped_column(Float, nullable=False)
    preference_score: Mapped[float] = mapped_column(Float, nullable=False)
    constraint_score: Mapped[float] = mapped_column(Float, nullable=False)
    calculation_details: Mapped[dict[str, object]] = mapped_column(
        JSONB, nullable=False, default=dict
    )

    analysis: Mapped[AnalysisModel] = relationship(back_populates="score")
