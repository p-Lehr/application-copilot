from pathlib import Path

from application_agent.domain.models import CandidateProfile

PROFILE_PATH = Path(__file__).parents[1] / "data" / "profiles" / "patrick_profile.json"

MOJIBAKE_SEQUENCES = (
    "Ã",
    "Â",
    "â€“",
)


def load_profile() -> CandidateProfile:
    if not PROFILE_PATH.exists():
        raise FileNotFoundError(f"Candidate profile not found: {PROFILE_PATH}")

    return CandidateProfile.model_validate_json(PROFILE_PATH.read_text(encoding="utf-8"))


def validate_evidence_references(profile: CandidateProfile) -> None:
    evidence_ids = {item.evidence_id for item in profile.evidence_items}

    missing_ids = {
        evidence_id
        for skill in profile.skills
        for evidence_id in skill.evidence_ids
        if evidence_id not in evidence_ids
    }

    if missing_ids:
        raise ValueError(f"Unknown evidence references: {sorted(missing_ids)}")


def validate_unique_evidence_ids(profile: CandidateProfile) -> None:
    evidence_ids = [item.evidence_id for item in profile.evidence_items]

    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("Duplicate evidence IDs found.")


def validate_encoding() -> None:
    profile_text = PROFILE_PATH.read_text(encoding="utf-8")

    found_sequences = [sequence for sequence in MOJIBAKE_SEQUENCES if sequence in profile_text]

    if found_sequences:
        raise ValueError(f"Possible mojibake sequences found: {found_sequences}")


def main() -> None:
    profile = load_profile()

    validate_evidence_references(profile)
    validate_unique_evidence_ids(profile)
    validate_encoding()

    print(
        "Candidate profile validation successful: "
        f"{len(profile.skills)} skills, "
        f"{len(profile.evidence_items)} evidence items."
    )


if __name__ == "__main__":
    main()
