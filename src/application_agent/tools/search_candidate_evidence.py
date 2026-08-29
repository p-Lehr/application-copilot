"""Tool adapter for the interchangeable evidence retrieval port."""

from pydantic import BaseModel, Field

from application_agent.adapters.retrieval.limits import MAX_RETRIEVAL_TOP_K
from application_agent.domain.models import (
    CandidateProfile,
    EvidenceCandidate,
    JobRequirement,
)
from application_agent.ports import RetrievalProvider


class SearchCandidateEvidenceInput(BaseModel):
    requirement: JobRequirement
    profile: CandidateProfile
    top_k: int = Field(default=5, ge=1, le=MAX_RETRIEVAL_TOP_K)


class SearchCandidateEvidenceOutput(BaseModel):
    candidates: list[EvidenceCandidate]


class SearchCandidateEvidenceTool:
    """Validate the tool boundary and delegate all retrieval to the injected port."""

    name = "search_candidate_evidence"
    description = "Search a candidate profile for evidence relevant to a job requirement."
    input_model = SearchCandidateEvidenceInput
    output_model = SearchCandidateEvidenceOutput

    def __init__(self, retriever: RetrievalProvider) -> None:
        self._retriever = retriever

    def execute(self, tool_input: SearchCandidateEvidenceInput) -> SearchCandidateEvidenceOutput:
        candidates = self._retriever.retrieve(
            tool_input.requirement,
            tool_input.profile,
            top_k=tool_input.top_k,
        )
        return self.output_model(candidates=candidates)
