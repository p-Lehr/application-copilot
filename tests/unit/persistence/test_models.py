from pgvector.sqlalchemy import VECTOR
from sqlalchemy import CheckConstraint, Table, UniqueConstraint, inspect

from application_agent.adapters.persistence.database import Base
from application_agent.adapters.persistence.models import (
    AnalysisModel,
    AnalysisScoreModel,
    EvidenceEmbeddingModel,
    EvidenceItemModel,
    JobModel,
    JobRequirementModel,
    MatchEvidenceModel,
    ProfileModel,
    RequirementMatchModel,
)


def test_all_expected_tables_are_registered() -> None:
    expected_tables = {
        "profiles",
        "evidence_items",
        "evidence_embeddings",
        "jobs",
        "job_requirements",
        "analyses",
        "analysis_scores",
        "requirement_matches",
        "match_evidence",
    }

    assert expected_tables == set(Base.metadata.tables)


def test_foreign_keys_point_to_internal_uuid_ids() -> None:
    expected_foreign_keys = {
        ("evidence_items", "profile_id"): ("profiles", "id"),
        ("evidence_embeddings", "evidence_item_id"): ("evidence_items", "id"),
        ("job_requirements", "job_id"): ("jobs", "id"),
        ("analyses", "job_id"): ("jobs", "id"),
        ("analyses", "profile_id"): ("profiles", "id"),
        ("analysis_scores", "analysis_id"): ("analyses", "id"),
        ("requirement_matches", "analysis_id"): ("analyses", "id"),
        ("requirement_matches", "requirement_id"): (
            "job_requirements",
            "id",
        ),
        ("match_evidence", "match_id"): (
            "requirement_matches",
            "id",
        ),
        ("match_evidence", "evidence_id"): (
            "evidence_items",
            "id",
        ),
    }

    actual_foreign_keys: dict[
        tuple[str, str],
        tuple[str, str],
    ] = {}

    for table_name, table in Base.metadata.tables.items():
        for foreign_key in table.foreign_keys:
            actual_foreign_keys[(table_name, foreign_key.parent.name)] = (
                foreign_key.column.table.name,
                foreign_key.column.name,
            )

    for source, target in expected_foreign_keys.items():
        assert actual_foreign_keys[source] == target


def test_foreign_key_delete_rules() -> None:
    expected_ondelete = {
        ("evidence_items", "profile_id"): None,
        ("evidence_embeddings", "evidence_item_id"): "CASCADE",
        ("job_requirements", "job_id"): "CASCADE",
        ("analyses", "job_id"): "RESTRICT",
        ("analyses", "profile_id"): "RESTRICT",
        ("analysis_scores", "analysis_id"): "CASCADE",
        ("requirement_matches", "analysis_id"): "CASCADE",
        ("match_evidence", "match_id"): "CASCADE",
        ("match_evidence", "evidence_id"): "RESTRICT",
    }

    actual_ondelete: dict[tuple[str, str], str | None] = {}

    for table_name, table in Base.metadata.tables.items():
        for foreign_key in table.foreign_keys:
            actual_ondelete[(table_name, foreign_key.parent.name)] = foreign_key.ondelete

    for source, expected_rule in expected_ondelete.items():
        assert actual_ondelete[source] == expected_rule


def test_required_unique_constraints_exist() -> None:
    expected_unique_constraints = {
        "evidence_items": {"profile_id", "evidence_id"},
        "evidence_embeddings": {"evidence_item_id", "model_name"},
        "job_requirements": {"job_id", "requirement_id"},
        "requirement_matches": {"analysis_id", "requirement_id"},
    }

    for table_name, expected_columns in expected_unique_constraints.items():
        table = Base.metadata.tables[table_name]

        unique_column_sets = {
            frozenset(column.name for column in constraint.columns)
            for constraint in table.constraints
            if isinstance(constraint, UniqueConstraint)
        }

        assert frozenset(expected_columns) in unique_column_sets


def test_match_evidence_has_composite_primary_key() -> None:
    table = Base.metadata.tables["match_evidence"]

    primary_key_columns = {column.name for column in table.primary_key.columns}

    assert primary_key_columns == {
        "match_id",
        "evidence_id",
    }


def test_check_constraints_exist() -> None:
    expected_tables_with_checks = {
        "job_requirements",
        "analysis_scores",
        "requirement_matches",
    }

    for table_name in expected_tables_with_checks:
        table = Base.metadata.tables[table_name]

        check_constraints = [
            constraint
            for constraint in table.constraints
            if isinstance(constraint, CheckConstraint)
        ]

        assert check_constraints, f"{table_name} should contain at least one CHECK constraint"


def test_relationships_are_configured() -> None:
    profile_relationships = inspect(ProfileModel).relationships
    job_relationships = inspect(JobModel).relationships
    analysis_relationships = inspect(AnalysisModel).relationships
    evidence_relationships = inspect(EvidenceItemModel).relationships

    assert any(
        relationship.mapper.class_ is EvidenceItemModel and relationship.uselist
        for relationship in profile_relationships
    )

    assert any(
        relationship.mapper.class_ is JobRequirementModel and relationship.uselist
        for relationship in job_relationships
    )

    assert any(
        relationship.mapper.class_ is AnalysisModel and relationship.uselist
        for relationship in job_relationships
    )

    assert any(
        relationship.mapper.class_ is RequirementMatchModel and relationship.uselist
        for relationship in analysis_relationships
    )

    assert any(
        relationship.mapper.class_ is AnalysisScoreModel and not relationship.uselist
        for relationship in analysis_relationships
    )
    assert any(
        relationship.mapper.class_ is EvidenceEmbeddingModel and relationship.uselist
        for relationship in evidence_relationships
    )


def test_evidence_embedding_columns() -> None:
    table = Base.metadata.tables["evidence_embeddings"]

    assert isinstance(table.c.embedding.type, VECTOR)
    assert table.c.embedding.type.dim == 1024
    assert all(not column.nullable for column in table.c)


def test_all_models_use_the_expected_tables() -> None:
    expected_mapping = {
        ProfileModel: "profiles",
        EvidenceItemModel: "evidence_items",
        EvidenceEmbeddingModel: "evidence_embeddings",
        JobModel: "jobs",
        JobRequirementModel: "job_requirements",
        AnalysisModel: "analyses",
        AnalysisScoreModel: "analysis_scores",
        RequirementMatchModel: "requirement_matches",
        MatchEvidenceModel: "match_evidence",
    }

    for model, expected_table in expected_mapping.items():
        table = inspect(model).local_table
        assert isinstance(table, Table)
        assert table.name == expected_table
