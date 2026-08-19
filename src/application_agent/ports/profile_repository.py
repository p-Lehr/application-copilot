from typing import Protocol

from application_agent.domain.models import CandidateProfile


class ProfileRepository(Protocol):
    def save(self, profile: CandidateProfile) -> None: ...

    def get_by_profile_id(self, profile_id: str) -> CandidateProfile | None: ...
