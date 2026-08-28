import json
from pathlib import Path
from typing import Any, cast

import yaml  # type: ignore[import-untyped]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASOURCE_UID = "application-agent-prometheus"


def _yaml(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], yaml.safe_load(path.read_text(encoding="utf-8")))


def test_prometheus_datasource_is_reproducibly_provisioned() -> None:
    config = _yaml(PROJECT_ROOT / "grafana" / "provisioning" / "datasources" / "prometheus.yml")
    datasource = config["datasources"][0]

    assert datasource == {
        "name": "Prometheus",
        "uid": DATASOURCE_UID,
        "type": "prometheus",
        "access": "proxy",
        "url": "http://prometheus:9090",
        "isDefault": True,
        "editable": False,
        "jsonData": {"timeInterval": "15s"},
    }


def test_grafana_synchronously_preinstalls_prometheus_plugin() -> None:
    compose = _yaml(PROJECT_ROOT / "compose.yaml")
    grafana = compose["services"]["grafana"]

    assert grafana["image"] == "grafana/grafana:13.2.0"
    assert grafana["environment"]["GF_PLUGINS_PREINSTALL_SYNC"] == "prometheus"
    assert grafana["environment"]["GF_SECURITY_ADMIN_USER"] == (
        "${GRAFANA_ADMIN_USER:?GRAFANA_ADMIN_USER is required}"
    )
    assert grafana["environment"]["GF_SECURITY_ADMIN_PASSWORD"] == (
        "${GRAFANA_ADMIN_PASSWORD:?GRAFANA_ADMIN_PASSWORD is required}"
    )


def test_dashboard_provider_uses_mounted_dashboard_directory() -> None:
    config = _yaml(PROJECT_ROOT / "grafana" / "provisioning" / "dashboards" / "dashboards.yml")
    provider = config["providers"][0]

    assert provider["type"] == "file"
    assert provider["options"]["path"] == "/var/lib/grafana/dashboards"
    assert provider["editable"] is False


def test_overview_dashboard_has_expected_panels_queries_and_datasource() -> None:
    path = PROJECT_ROOT / "grafana" / "dashboards" / "application-agent-overview.json"
    raw = path.read_text(encoding="utf-8")
    dashboard = json.loads(raw)
    panels = dashboard["panels"]

    assert dashboard["title"] == "Application Agent - Overview"
    assert dashboard["uid"] == "application-agent-overview"
    assert {(panel["title"], panel["type"]) for panel in panels} == {
        ("Analysen gesamt", "stat"),
        ("Fehlgeschlagene Analysen", "stat"),
        ("LLM Requests", "stat"),
        ("LLM Retries", "stat"),
        ("Analyse-Latenz", "timeseries"),
        ("LLM-Latenz", "timeseries"),
        ("Embedding-Latenz", "timeseries"),
        ("Retrieval-Latenz", "timeseries"),
        ("Persistence-Latenz", "timeseries"),
    }
    assert all(panel["datasource"]["uid"] == DATASOURCE_UID for panel in panels)

    expressions = [target["expr"] for panel in panels for target in panel["targets"]]
    assert "sum(application_analysis_total)" in expressions
    assert "sum(application_analysis_failures_total)" in expressions
    assert "sum(application_llm_requests_total)" in expressions
    assert "sum(application_llm_retries_total)" in expressions
    latency_expressions = [
        expression for expression in expressions if "duration_seconds" in expression
    ]
    assert len(latency_expressions) == 10
    assert sum("histogram_quantile(0.95" in expression for expression in expressions) == 5
    assert all("$__range" in expression for expression in latency_expressions)
    assert not any("[1m]" in expression for expression in expressions)

    lowered = raw.casefold()
    for forbidden in (
        "request_id",
        "analysis_id",
        "job_id",
        "requirement_id",
        "profile_id",
        "job_text",
        "localhost",
    ):
        assert forbidden not in lowered
