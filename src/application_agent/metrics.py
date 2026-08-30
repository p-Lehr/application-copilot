"""Central low-cardinality Prometheus application metrics."""

from prometheus_client import REGISTRY, CollectorRegistry, Counter, Histogram

ANALYSIS_DURATION_BUCKETS = (30, 60, 120, 300, 600, 900, 1800)
LLM_DURATION_BUCKETS = (1, 3, 5, 10, 20, 30, 60, 120, 300, 600)
EMBEDDING_DURATION_BUCKETS = (0.25, 0.5, 1, 2, 3, 5, 10, 20, 30)
RETRIEVAL_DURATION_BUCKETS = (0.5, 1, 2, 3, 5, 10, 20, 30, 60)
PERSISTENCE_DURATION_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5)
AGENT_RUN_DURATION_BUCKETS = (0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600)

ANALYSIS_TOTAL = Counter("application_analysis_total", "Started analysis operations")
ANALYSIS_FAILURES_TOTAL = Counter(
    "application_analysis_failures_total", "Failed analysis operations"
)
ANALYSIS_DURATION_SECONDS = Histogram(
    "application_analysis_duration_seconds",
    "Analysis operation duration",
    ("status",),
    buckets=ANALYSIS_DURATION_BUCKETS,
)

LLM_REQUESTS_TOTAL = Counter("application_llm_requests_total", "Logical LLM operations", ("model",))
LLM_RETRIES_TOTAL = Counter("application_llm_retries_total", "LLM retry attempts", ("model",))
LLM_FAILURES_TOTAL = Counter(
    "application_llm_failures_total", "Failed logical LLM operations", ("model",)
)
LLM_REQUEST_DURATION_SECONDS = Histogram(
    "application_llm_request_duration_seconds",
    "Logical LLM operation duration",
    ("model", "status"),
    buckets=LLM_DURATION_BUCKETS,
)
LLM_PROMPT_TOKENS_TOTAL = Counter(
    "application_llm_prompt_tokens_total", "Prompt tokens reported by the LLM", ("model",)
)
LLM_GENERATED_TOKENS_TOTAL = Counter(
    "application_llm_generated_tokens_total", "Generated tokens reported by the LLM", ("model",)
)

EMBEDDING_REQUESTS_TOTAL = Counter(
    "application_embedding_requests_total", "Logical embedding operations", ("model",)
)
EMBEDDING_RETRIES_TOTAL = Counter(
    "application_embedding_retries_total", "Embedding retry attempts", ("model",)
)
EMBEDDING_FAILURES_TOTAL = Counter(
    "application_embedding_failures_total", "Failed embedding operations", ("model",)
)
EMBEDDING_REQUEST_DURATION_SECONDS = Histogram(
    "application_embedding_request_duration_seconds",
    "Logical embedding operation duration",
    ("model", "status"),
    buckets=EMBEDDING_DURATION_BUCKETS,
)

RETRIEVAL_REQUESTS_TOTAL = Counter(
    "application_retrieval_requests_total", "Retrieval operations", ("retriever",)
)
RETRIEVAL_FAILURES_TOTAL = Counter(
    "application_retrieval_failures_total", "Failed retrieval operations", ("retriever",)
)
RETRIEVAL_DURATION_SECONDS = Histogram(
    "application_retrieval_duration_seconds",
    "Retrieval operation duration",
    ("retriever", "status"),
    buckets=RETRIEVAL_DURATION_BUCKETS,
)

PERSISTENCE_OPERATIONS_TOTAL = Counter(
    "application_persistence_operations_total", "Persistence operations", ("operation",)
)
PERSISTENCE_FAILURES_TOTAL = Counter(
    "application_persistence_failures_total", "Failed persistence operations", ("operation",)
)
PERSISTENCE_DURATION_SECONDS = Histogram(
    "application_persistence_duration_seconds",
    "Persistence operation duration",
    ("operation", "status"),
    buckets=PERSISTENCE_DURATION_BUCKETS,
)


class AgentMetrics:
    """Low-cardinality agent metrics with an injectable Prometheus registry."""

    def __init__(self, registry: CollectorRegistry = REGISTRY) -> None:
        self.runs_total = Counter(
            "application_agent_runs_total",
            "Completed controlled agent runs",
            ("status",),
            registry=registry,
        )
        self.tool_calls_total = Counter(
            "application_agent_tool_calls_total",
            "Actual controlled agent tool invocation attempts",
            ("tool", "status"),
            registry=registry,
        )
        self.run_duration_seconds = Histogram(
            "application_agent_run_duration_seconds",
            "Controlled agent run duration",
            ("status",),
            buckets=AGENT_RUN_DURATION_BUCKETS,
            registry=registry,
        )

    def record_run(self, *, status: str, duration_seconds: float) -> None:
        self.runs_total.labels(status=status).inc()
        self.run_duration_seconds.labels(status=status).observe(duration_seconds)

    def record_tool_call(self, *, tool: str, status: str) -> None:
        self.tool_calls_total.labels(tool=tool, status=status).inc()


AGENT_METRICS = AgentMetrics()
