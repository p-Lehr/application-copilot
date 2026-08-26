from __future__ import annotations

from contextlib import AbstractContextManager
from typing import cast

import pytest
from sqlalchemy.orm import Session, sessionmaker

from application_agent.adapters.retrieval import PgVectorEvidenceRetriever
from application_agent.domain.enums import RequirementCategory, RequirementObligation
from application_agent.domain.models import CandidateProfile, JobRequirement, RolePreferences
from application_agent.errors import EmbeddingProviderError
from application_agent.ports import RetrievalProvider
from application_agent.requirement_embedding_text import RequirementEmbeddingTextBuilder


def _requirement() -> JobRequirement:
    return JobRequirement(
        requirement_id="req-1",
        description="AWS data pipelines",
        normalized_name="Cloud Data Pipelines",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="AWS data pipelines",
        mentioned_technologies=["AWS"],
    )


def _profile() -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Profile",
        role_preferences=RolePreferences(),
    )


class RecordingProvider:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.texts.append(text)
        return [1.0] + [0.0] * 1023


class FakeResult:
    def __init__(self, rows: list[tuple[str, float]]) -> None:
        self._rows = rows

    def all(self) -> list[tuple[str, float]]:
        return self._rows


class FakeSession:
    def __init__(self, rows: list[tuple[str, float]]) -> None:
        self._rows = rows

    def __enter__(self) -> FakeSession:
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def execute(self, statement: object) -> FakeResult:
        return FakeResult(self._rows)


class FakeSessionFactory:
    def __init__(self, rows: list[tuple[str, float]]) -> None:
        self._rows = rows

    def __call__(self) -> AbstractContextManager[FakeSession]:
        return FakeSession(self._rows)


def _factory(rows: list[tuple[str, float]]) -> sessionmaker[Session]:
    return cast(sessionmaker[Session], FakeSessionFactory(rows))


def test_retriever_uses_built_text_and_maps_candidates() -> None:
    provider = RecordingProvider()
    builder = RequirementEmbeddingTextBuilder()
    retriever: RetrievalProvider = PgVectorEvidenceRetriever(
        provider,
        _factory([("ev-1", 0.17), ("ev-2", 0.4)]),
        builder,
        "model-a",
    )

    candidates = retriever.retrieve(_requirement(), _profile(), top_k=2)

    assert provider.texts == [builder.build(_requirement())]
    assert [candidate.evidence_id for candidate in candidates] == ["ev-1", "ev-2"]
    assert [candidate.score for candidate in candidates] == [8300, 6000]
    assert candidates[0].reasons == ["semantic vector match; cosine_similarity=0.8300"]


def test_empty_result_is_returned_unchanged() -> None:
    retriever = PgVectorEvidenceRetriever(
        RecordingProvider(), _factory([]), RequirementEmbeddingTextBuilder(), "missing-model"
    )

    assert retriever.retrieve(_requirement(), _profile()) == []


def test_top_k_ten_is_accepted() -> None:
    provider = RecordingProvider()
    retriever = PgVectorEvidenceRetriever(
        provider, _factory([]), RequirementEmbeddingTextBuilder(), "model-a"
    )

    assert retriever.retrieve(_requirement(), _profile(), top_k=10) == []
    assert len(provider.texts) == 1


@pytest.mark.parametrize("top_k", [0, 11])
def test_invalid_top_k_is_rejected_before_embedding(top_k: int) -> None:
    provider = RecordingProvider()
    retriever = PgVectorEvidenceRetriever(
        provider, _factory([]), RequirementEmbeddingTextBuilder(), "model-a"
    )

    with pytest.raises(ValueError, match="between 1 and 10"):
        retriever.retrieve(_requirement(), _profile(), top_k=top_k)

    assert provider.texts == []


def test_embedding_provider_error_is_not_swallowed() -> None:
    class FailingProvider:
        def embed(self, text: str) -> list[float]:
            raise EmbeddingProviderError("failed")

    retriever = PgVectorEvidenceRetriever(
        FailingProvider(), _factory([]), RequirementEmbeddingTextBuilder(), "model-a"
    )

    with pytest.raises(EmbeddingProviderError, match="failed"):
        retriever.retrieve(_requirement(), _profile())
