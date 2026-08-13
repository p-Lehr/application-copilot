"""Port for interchangeable evidence retrieval implementations."""

from typing import Protocol

from application_agent.domain.models import CandidateProfile, EvidenceCandidate, JobRequirement


class RetrievalProvider(Protocol):
    def retrieve(
        self,
        requirement: JobRequirement,
        profile: CandidateProfile,
        top_k: int = 5,
    ) -> list[EvidenceCandidate]: ...
