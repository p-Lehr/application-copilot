from application_agent.application import IndexEvidenceEmbeddingsUseCase
from application_agent.domain.enums import VerificationStatus
from application_agent.domain.models import CandidateProfile, ExperienceEvidence, RolePreferences
from application_agent.errors import EmbeddingProviderError
from application_agent.evidence_embedding_text import EvidenceEmbeddingTextBuilder


def _evidence(evidence_id: str) -> ExperienceEvidence:
    return ExperienceEvidence(
        evidence_id=evidence_id,
        claim=f"Claim {evidence_id}",
        context="Professional context",
        technologies=["Python"],
        responsibilities=["Development"],
        source_reference="profile.json",
        verification_status=VerificationStatus.VERIFIED,
    )


def _profile(*evidence: ExperienceEvidence) -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Profile summary",
        role_preferences=RolePreferences(),
        evidence_items=list(evidence),
    )


class RecordingProvider:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.texts.append(text)
        return [float(len(self.texts))] * 1024


class RecordingRepository:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, list[float]]] = []

    def upsert(self, *, evidence_id: str, model_name: str, embedding: list[float]) -> None:
        self.calls.append((evidence_id, model_name, embedding))


def test_indexes_each_evidence_once_with_built_text_and_model() -> None:
    provider = RecordingProvider()
    repository = RecordingRepository()
    builder = EvidenceEmbeddingTextBuilder()
    evidence = [_evidence("ev-1"), _evidence("ev-2")]
    use_case = IndexEvidenceEmbeddingsUseCase(provider, repository, builder, "model-a")

    result = use_case.index_profile(_profile(*evidence))

    assert result.indexed == 2
    assert provider.texts == [builder.build(item) for item in evidence]
    assert [(call[0], call[1]) for call in repository.calls] == [
        ("ev-1", "model-a"),
        ("ev-2", "model-a"),
    ]
    assert repository.calls[0][2] == [1.0] * 1024
    assert repository.calls[1][2] == [2.0] * 1024


def test_empty_profile_is_a_successful_noop() -> None:
    provider = RecordingProvider()
    repository = RecordingRepository()
    use_case = IndexEvidenceEmbeddingsUseCase(
        provider, repository, EvidenceEmbeddingTextBuilder(), "model-a"
    )

    result = use_case.index_profile(_profile())

    assert result.indexed == 0
    assert provider.texts == []
    assert repository.calls == []


def test_provider_error_is_not_swallowed() -> None:
    class FailingProvider:
        def embed(self, text: str) -> list[float]:
            raise EmbeddingProviderError("failed")

    use_case = IndexEvidenceEmbeddingsUseCase(
        FailingProvider(), RecordingRepository(), EvidenceEmbeddingTextBuilder(), "model-a"
    )

    try:
        use_case.index_profile(_profile(_evidence("ev-1")))
    except EmbeddingProviderError as error:
        assert str(error) == "failed"
    else:
        raise AssertionError("EmbeddingProviderError was swallowed")
