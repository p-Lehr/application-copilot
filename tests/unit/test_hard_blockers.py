from tests.unit.test_scoring import match, requirement

from application_agent.domain.enums import RequirementCategory, VerificationStatus
from application_agent.domain.models import CandidateProfile, RolePreferences
from application_agent.hard_blockers import HardBlockerEvaluator


def profile() -> CandidateProfile:
    return CandidateProfile(
        profile_id="profile-1",
        summary="Test profile",
        role_preferences=RolePreferences(location_constraints=["Berlin"], maximum_travel=0.2),
    )


def test_unresolved_location_condition_is_not_invented_as_confirmed_conflict() -> None:
    req = requirement("location", category=RequirementCategory.LOCATION)
    blockers = HardBlockerEvaluator().evaluate(
        [req], [match("location", VerificationStatus.UNSUPPORTED)], profile()
    )

    assert len(blockers) == 1
    assert blockers[0].blocker_type == "LOCATION"
    assert blockers[0].confirmed is False
    assert blockers[0].requirement_id == "location"


def test_unresolved_travel_condition_is_not_invented_as_confirmed_conflict() -> None:
    req = requirement("travel", category=RequirementCategory.TRAVEL)
    blockers = HardBlockerEvaluator().evaluate(
        [req], [match("travel", VerificationStatus.CONFLICTING)], profile()
    )

    assert blockers[0].blocker_type == "TRAVEL"
    assert blockers[0].confirmed is False


def test_missing_technology_is_not_a_hard_blocker() -> None:
    req = requirement("kubernetes", category=RequirementCategory.TECHNOLOGY)

    assert (
        HardBlockerEvaluator().evaluate(
            [req], [match("kubernetes", VerificationStatus.UNSUPPORTED)], profile()
        )
        == []
    )


def test_verified_constraint_does_not_create_blocker() -> None:
    req = requirement("language", category=RequirementCategory.LANGUAGE)
    assert HardBlockerEvaluator().evaluate([req], [match("language")], profile()) == []
