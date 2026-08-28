from typing import Any, cast

from prometheus_client import Counter, Histogram

from application_agent import metrics


def test_metric_collectors_define_only_controlled_low_cardinality_labels() -> None:
    allowed = {"model", "operation", "retriever", "status"}
    forbidden = {"request_id", "analysis_id", "job_id", "requirement_id", "error"}
    collectors: tuple[Counter | Histogram, ...] = (
        metrics.ANALYSIS_TOTAL,
        metrics.ANALYSIS_FAILURES_TOTAL,
        metrics.ANALYSIS_DURATION_SECONDS,
        metrics.LLM_REQUESTS_TOTAL,
        metrics.LLM_RETRIES_TOTAL,
        metrics.LLM_FAILURES_TOTAL,
        metrics.LLM_REQUEST_DURATION_SECONDS,
        metrics.LLM_PROMPT_TOKENS_TOTAL,
        metrics.LLM_GENERATED_TOKENS_TOTAL,
        metrics.EMBEDDING_REQUESTS_TOTAL,
        metrics.EMBEDDING_RETRIES_TOTAL,
        metrics.EMBEDDING_FAILURES_TOTAL,
        metrics.EMBEDDING_REQUEST_DURATION_SECONDS,
        metrics.RETRIEVAL_REQUESTS_TOTAL,
        metrics.RETRIEVAL_FAILURES_TOTAL,
        metrics.RETRIEVAL_DURATION_SECONDS,
        metrics.PERSISTENCE_OPERATIONS_TOTAL,
        metrics.PERSISTENCE_FAILURES_TOTAL,
        metrics.PERSISTENCE_DURATION_SECONDS,
    )

    for collector in collectors:
        label_names = set(cast(Any, collector)._labelnames)
        assert label_names <= allowed
        assert label_names.isdisjoint(forbidden)
