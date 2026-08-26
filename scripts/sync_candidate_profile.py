import argparse
import json
from pathlib import Path

from application_agent.adapters.persistence.database import (
    create_db_engine,
    create_session_factory,
)
from application_agent.adapters.persistence.profile_repository import (
    PostgreSQLProfileRepository,
)
from application_agent.config import Settings
from application_agent.domain.models.candidate import CandidateProfile


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path("data/profiles/patrick_profile.json"),
    )
    args = parser.parse_args()

    settings = Settings()

    if settings.database_url is None:
        print("success: false (DATABASE_URL is not configured)")
        return 1

    profile_data = json.loads(args.profile.read_text(encoding="utf-8"))
    profile = CandidateProfile.model_validate(profile_data)

    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    repository = PostgreSQLProfileRepository(session_factory)
    repository.save(profile)

    print(f"profile_id: {profile.profile_id}")
    print(f"evidence_items: {len(profile.evidence_items)}")
    print("success: true")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
