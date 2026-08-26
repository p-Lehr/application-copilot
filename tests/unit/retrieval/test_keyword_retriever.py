from copy import deepcopy

import pytest

from application_agent.adapters.retrieval import KeywordEvidenceRetriever
from application_agent.domain.enums import (
    RequirementCategory,
    RequirementObligation,
    VerificationStatus,
)
from application_agent.domain.models import (
    CandidateProfile,
    ExperienceEvidence,
    JobRequirement,
    RolePreferences,
    Skill,
)
from application_agent.ports import RetrievalProvider


def make_requirement(
    *,
    description: str = "Python development",
    normalized_name: str = "python",
    technologies: list[str] | None = None,
) -> JobRequirement:
    return JobRequirement(
        requirement_id="req-1",
        description=description,
        normalized_name=normalized_name,
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text=description,
        mentioned_technologies=technologies or [],
    )


def make_evidence(
    evidence_id: str,
    *,
    claim: str = "Unrelated claim",
    context: str = "Project work",
    project: str | None = None,
    technologies: list[str] | None = None,
    responsibilities: list[str] | None = None,
) -> ExperienceEvidence:
    return ExperienceEvidence(
        evidence_id=evidence_id,
        claim=claim,
        context=context,
        project=project,
        technologies=technologies or [],
        responsibilities=responsibilities or [],
        source_reference="test fixture",
        verification_status=VerificationStatus.VERIFIED,
    )


def make_profile(
    evidence: list[ExperienceEvidence], skills: list[Skill] | None = None
) -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Test profile",
        role_preferences=RolePreferences(),
        skills=skills or [],
        evidence_items=evidence,
    )


def test_retriever_satisfies_port() -> None:
    retriever: RetrievalProvider = KeywordEvidenceRetriever()
    assert retriever.retrieve(make_requirement(), make_profile([])) == []


def test_exact_technology_overlap_scores_five_plus_keyword() -> None:
    profile = make_profile([make_evidence("ev-python", technologies=["PYTHON"])])
    result = KeywordEvidenceRetriever().retrieve(make_requirement(technologies=["Python"]), profile)

    assert result[0].score == 6
    assert "exact technology overlap (+5): python" in result[0].reasons


def test_matching_skill_adds_link_score() -> None:
    evidence = make_evidence("ev-linked")
    skill = Skill(
        skill_id="skill-python",
        name="Python",
        normalized_name="python",
        category="PROGRAMMING",
        proficiency="ADVANCED",
        evidence_ids=[evidence.evidence_id],
    )

    result = KeywordEvidenceRetriever().retrieve(
        make_requirement(), make_profile([evidence], [skill])
    )

    assert result == [
        result[0].model_copy(update={"score": 4, "reasons": ["linked matching skill (+4): python"]})
    ]


def test_bilingual_synonym_match_scores_three() -> None:
    evidence = make_evidence("ev-ai", claim="Built artificial intelligence solutions")
    requirement = make_requirement(
        description="Erfahrung mit KI", normalized_name="KI", technologies=[]
    )

    result = KeywordEvidenceRetriever().retrieve(requirement, make_profile([evidence]))

    assert result[0].score == 3
    assert result[0].reasons == ["synonym/alias match (+3): artificial intelligence"]


def test_keyword_matches_use_all_requested_evidence_fields_and_are_capped() -> None:
    evidence = make_evidence(
        "ev-fields",
        claim="Designed scalable services",
        context="Backend platform",
        project="Migration",
        responsibilities=["Automation"],
    )
    requirement = make_requirement(
        description="Scalable backend platform migration automation",
        normalized_name="service delivery",
    )

    result = KeywordEvidenceRetriever().retrieve(requirement, make_profile([evidence]))

    assert result[0].score == 3
    assert result[0].reasons == ["keyword matches (+3): automation, backend, migration"]


def test_no_match_returns_empty_list() -> None:
    result = KeywordEvidenceRetriever().retrieve(
        make_requirement(description="Kubernetes administration", normalized_name="kubernetes"),
        make_profile([make_evidence("ev-python", technologies=["Python"])]),
    )

    assert result == []


def test_duplicate_evidence_ids_are_returned_once() -> None:
    evidence = make_evidence("ev-duplicate", technologies=["Python"])
    result = KeywordEvidenceRetriever().retrieve(
        make_requirement(technologies=["Python"]),
        make_profile([evidence, evidence.model_copy(deep=True)]),
    )

    assert [candidate.evidence_id for candidate in result] == ["ev-duplicate"]


def test_top_k_accepts_ten_and_rejects_values_outside_bounds() -> None:
    evidence = [make_evidence(f"ev-{number}", technologies=["Python"]) for number in range(11)]
    retriever = KeywordEvidenceRetriever()

    assert (
        len(
            retriever.retrieve(
                make_requirement(technologies=["Python"]), make_profile(evidence), top_k=5
            )
        )
        == 5
    )
    assert (
        len(
            retriever.retrieve(
                make_requirement(technologies=["Python"]), make_profile(evidence), top_k=10
            )
        )
        == 10
    )
    for invalid_top_k in (0, 11):
        with pytest.raises(ValueError, match="top_k must be between 1 and 10"):
            retriever.retrieve(make_requirement(), make_profile(evidence), top_k=invalid_top_k)


def test_equal_scores_are_sorted_by_evidence_id() -> None:
    evidence = [
        make_evidence("ev-z", technologies=["Python"]),
        make_evidence("ev-a", technologies=["Python"]),
    ]

    result = KeywordEvidenceRetriever().retrieve(
        make_requirement(technologies=["Python"]), make_profile(evidence)
    )

    assert [candidate.evidence_id for candidate in result] == ["ev-a", "ev-z"]


def test_retrieval_does_not_mutate_inputs() -> None:
    requirement = make_requirement(technologies=["Python"])
    profile = make_profile([make_evidence("ev-python", technologies=["Python"])])
    original_requirement = deepcopy(requirement)
    original_profile = deepcopy(profile)

    KeywordEvidenceRetriever().retrieve(requirement, profile)

    assert requirement == original_requirement
    assert profile == original_profile
