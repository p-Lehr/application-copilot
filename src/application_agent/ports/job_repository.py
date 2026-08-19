from typing import Protocol

from application_agent.domain.models import JobAdvertisement


class JobRepository(Protocol):
    def save(self, job: JobAdvertisement) -> None: ...

    def get_by_job_id(self, job_id: str) -> JobAdvertisement | None: ...
