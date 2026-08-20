from typing import Protocol


class EvidenceEmbeddingRepository(Protocol):
    def upsert(self, *, evidence_id: str, model_name: str, embedding: list[float]) -> None: ...
