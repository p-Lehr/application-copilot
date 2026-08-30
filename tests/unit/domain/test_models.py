from datetime import date

import pytest
from pydantic import ValidationError

from application_agent.domain.enums import (
    AgentPhase,
    Recommendation,
    RequirementCategory,
    RequirementObligation,
    RequirementProgressStatus,
    VerificationStatus,
)
from application_agent.domain.models import (
    AgentState,
    CandidateProfile,
    ExperienceEvidence,
    FitScore,
    JobAdvertisement,
    JobFitReport,
    JobRequirement,
    RequirementMatch,
    RequirementProgress,
    RolePreferences,
    Skill,
)


def make_requirement() -> JobRequirement:
    return JobRequirement(
        requirement_id="requirement-python",
        description="At least three years of Python experience",
        normalized_name="python",
        category=RequirementCategory.TECHNOLOGY,
        obligation=RequirementObligation.MUST,
        importance=1.0,
        source_text="Mindestens drei Jahre Python-Erfahrung",
        required_years=3,
        mentioned_technologies=["Python"],
    )


def make_job(requirement: JobRequirement) -> JobAdvertisement:
    return JobAdvertisement(
        job_id="job-1",
        title="Backend Engineer",
        company="Example GmbH",
        raw_text="We seek an experienced Python backend engineer.",
        source="local-test-fixture",
        location="Berlin",
        employment_type="FULL_TIME",
        parsed_requirements=[requirement],
        metadata={"language": "en"},
    )


def test_valid_candidate_profile_contains_all_specified_core_fields() -> None:
    evidence = ExperienceEvidence(
        evidence_id="evidence-1",
        claim="Developed Python services",
        context="Backend platform",
        organization="Example GmbH",
        project="Platform modernization",
        period="2021-2025",
        technologies=["Python"],
        responsibilities=["Service development"],
        measurable_result="Reduced latency by 20 percent",
        source_reference="CV, work experience 1",
        verification_status=VerificationStatus.VERIFIED,
    )
    profile = CandidateProfile(
        profile_id="candidate-1",
        summary="Backend engineer with Python experience.",
        role_preferences=RolePreferences(
            preferred_roles=["Backend Engineer"],
            unwanted_roles=["Sales Manager"],
            preferred_technical_share=0.8,
            preferred_organizational_share=0.2,
            remote_preference="HYBRID",
            maximum_travel=0.2,
            preferred_industries=["Technology"],
            excluded_industries=["Gambling"],
            location_constraints=["Berlin or remote"],
            salary_expectation_optional=80000,
        ),
        skills=[
            Skill(
                skill_id="skill-python",
                name="Python",
                normalized_name="python",
                category="PROGRAMMING_LANGUAGE",
                proficiency="ADVANCED",
                years_of_experience=4.5,
                last_used=date(2026, 8, 1),
                evidence_ids=[evidence.evidence_id],
            )
        ],
        work_experiences=[{"role": "Backend Engineer"}],
        projects=[{"name": "Platform modernization"}],
        education=[{"degree": "B.Sc."}],
        certifications=[{"name": "AWS Associate"}],
        constraints={"notice_period": "three months"},
        evidence_items=[evidence],
    )

    assert profile.profile_id == "candidate-1"
    assert profile.evidence_items == [evidence]
    assert profile.skills[0].years_of_experience == 4.5


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_invalid_confidence_is_rejected(confidence: float) -> None:
    with pytest.raises(ValidationError):
        RequirementMatch(
            requirement_id="requirement-1",
            status=VerificationStatus.VERIFIED,
            confidence=confidence,
            explanation="Supported by evidence.",
        )


@pytest.mark.parametrize("score", [-0.1, 100.1])
def test_invalid_score_is_rejected(score: float) -> None:
    with pytest.raises(ValidationError):
        FitScore(
            total_score=score,
            technical_score=80,
            experience_score=80,
            responsibility_score=80,
            preference_score=80,
            constraint_score=80,
        )


def test_negative_experience_years_are_rejected() -> None:
    skill_data = {
        "skill_id": "skill-1",
        "name": "Python",
        "normalized_name": "python",
        "category": "PROGRAMMING_LANGUAGE",
        "proficiency": "ADVANCED",
        "years_of_experience": -1,
    }
    with pytest.raises(ValidationError):
        Skill.model_validate(skill_data)

    with pytest.raises(ValidationError):
        JobRequirement.model_validate(
            {
                **make_requirement().model_dump(),
                "required_years": -1,
            }
        )


def test_unspecified_skill_experience_years_are_allowed() -> None:
    skill = Skill(
        skill_id="skill-1",
        name="Python",
        normalized_name="python",
        category="PROGRAMMING_LANGUAGE",
        proficiency="NOT_SPECIFIED",
        years_of_experience=None,
    )

    assert skill.years_of_experience is None


def test_invalid_enum_input_is_rejected() -> None:
    with pytest.raises(ValidationError):
        JobRequirement.model_validate(
            {
                **make_requirement().model_dump(),
                "category": "DATABASE",
            }
        )


def test_complete_small_job_fit_report_and_agent_state() -> None:
    requirement = make_requirement()
    job = make_job(requirement)
    match = RequirementMatch(
        requirement_id=requirement.requirement_id,
        status=VerificationStatus.VERIFIED,
        evidence_ids=["evidence-python"],
        confidence=0.95,
        explanation="Four years of verified Python experience.",
        transfer_reasoning=None,
        human_review_required=False,
        warnings=[],
    )
    score = FitScore(
        total_score=90,
        technical_score=95,
        experience_score=90,
        responsibility_score=85,
        preference_score=80,
        constraint_score=100,
        hard_blockers=[],
        calculation_details={"must_weight": 0.6},
    )
    report = JobFitReport(
        job=job,
        matches=[match],
        fit_score=score,
        strengths=["Verified Python experience"],
        gaps=[],
        risks=[],
        unsupported_claims=[],
        recommendation=Recommendation.APPLY,
        positioning_strategy="Lead with verified backend delivery.",
        interview_topics=["System design"],
        metadata={"model": "test-model", "prompt_version": "1"},
    )
    state = AgentState(
        job_id=job.job_id,
        phase=AgentPhase.COMPLETED,
        parsed_requirements=[requirement],
        requirement_progress=[
            RequirementProgress(
                requirement_id=requirement.requirement_id,
                status=RequirementProgressStatus.VALIDATED,
            )
        ],
        matches=[match],
        unresolved_items=[],
        warnings=[],
        final_report=report,
    )

    assert report.job == job
    assert state.final_report == report
    assert state.phase is AgentPhase.COMPLETED
    assert state.matches[0].requirement_id == requirement.requirement_id
