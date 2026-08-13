from pathlib import Path

from application_agent.domain.models import CandidateProfile

PROFILE_PATH = Path(__file__).parents[3] / "data" / "profiles" / "patrick_profile.json"


def load_profile() -> CandidateProfile:
    return CandidateProfile.model_validate_json(PROFILE_PATH.read_text(encoding="utf-8"))


def test_patrick_profile_validates_against_candidate_profile() -> None:
    profile = load_profile()

    assert profile.profile_id == "patrick_profile_v1"
    assert len(profile.skills) == 20
    assert len(profile.evidence_items) == 28


def test_all_skill_evidence_ids_exist() -> None:
    profile = load_profile()
    evidence_ids = {item.evidence_id for item in profile.evidence_items}

    assert all(
        evidence_id in evidence_ids
        for skill in profile.skills
        for evidence_id in skill.evidence_ids
    )


def test_all_evidence_ids_are_unique() -> None:
    profile = load_profile()
    evidence_ids = [item.evidence_id for item in profile.evidence_items]

    assert len(evidence_ids) == len(set(evidence_ids))


def test_profile_contains_no_typical_mojibake_sequences() -> None:
    profile_text = PROFILE_PATH.read_text(encoding="utf-8")

    assert "Ã" not in profile_text
    assert "Â" not in profile_text
    assert "â€“" not in profile_text
