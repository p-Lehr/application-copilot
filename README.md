# Local Evidence-Based Application Agent

A local, evidence-based AI application for analyzing job advertisements against a structured candidate profile.

The system extracts requirements from job postings, retrieves relevant evidence from the candidate profile, validates matches, calculates a fit score, and generates a recommendation.

The project is designed as a small production-oriented AI system rather than a standalone LLM prototype.

---

## Project Goals

The main goals of the project are:

- structured and reproducible job analysis
- evidence-based matching instead of unsupported LLM claims
- local LLM execution through Ollama
- clear separation between domain logic, application logic, and infrastructure
- persistent analysis results
- testable and replaceable AI components
- production-oriented engineering practices

The project also serves as a practical learning environment for AI/ML engineering topics such as:

- API development
- relational databases
- vector search
- retrieval systems
- LLM integration
- testing
- containerization
- CI/CD
- observability
- infrastructure as code

---

## Current Architecture

```text
                         Job Advertisement
                                |
                                v
                  Requirement Parser V2
                Two-Stage Batched Extraction
                         /          \
                        /            \
                       v              v
              Stage 1: Source     Stage 2: Atomic
                 Selection        Requirement Extraction
                       \              /
                        \            /
                         v          v
                 Deterministic Aggregation
                 + Provenance Mapping
                                |
                                v
                       JobRequirements
                                |
                                v
                    HybridEvidenceRetriever
                         /           \
                        /             \
                       v               v
          KeywordEvidenceRetriever   PgVectorEvidenceRetriever
                       \               /
                        \             /
                         ---- RRF ----
                              |
                              v
                       EvidenceCandidates
                              |
                              v
                        EvidenceMatcher
                              |
                              v
                         ClaimValidator
                              |
                              v
                           Scoring
                              |
                              v
                       Recommendation
                              |
                              v
                     PostgreSQL Persistence
```

The architecture follows a ports-and-adapters approach.

Domain and application logic are kept independent from infrastructure technologies such as:

- SQLAlchemy
- PostgreSQL
- pgvector
- Ollama
- FastAPI
- Docker / Docker Compose

Infrastructure implementations are injected through explicit ports.

---

## Current Features

### Structured Candidate Profile

Candidate information is represented through typed domain models.

The profile contains structured evidence such as:

- professional experience
- technical skills
- project experience
- education
- responsibilities
- measurable results
- languages

Each evidence item has a stable business-level `evidence_id`.

### Structured Job Requirement Extraction

Job advertisements are converted into structured `JobRequirement` objects by a two-stage, batched parser.

The current parser architecture separates source discovery from atomic extraction:

```text
Raw Job Segments
      |
      v
Stage 1: Requirement Source Extraction
      |
      | relevant source_segment_ids
      v
Stage 2: Atomic Requirement Extraction
      | batched, default batch size = 5
      v
Deterministic Aggregation
      |
      v
JobRequirement objects
```

Stage 1 is intentionally recall-oriented: it selects source segments that contain at least one potentially relevant requirement. Stage 2 receives only those selected segments and extracts one or more independently assessable requirements from each segment.

The LLM does **not** generate the final `source_text`. It returns source segment identifiers, while Python maps those identifiers back to the exact original job-advertisement text. This keeps provenance deterministic and prevents paraphrased or hallucinated source quotations.

The parser also assigns global requirement IDs deterministically, derives importance from obligation, validates source IDs, preserves source order, and applies only conservative deterministic deduplication. Failed Stage-2 batches fail the complete parse instead of returning silent partial results.

Current parser configuration used for the Phase-17 baseline:

```text
Stage 1 prompt: requirement-source-extraction-v1.1
Stage 2 prompt: atomic-requirement-extraction-v1.0
Stage 2 batch size: 5
Evaluation model: qwen3.5:9b
Temperature: 0.0
```

Requirements contain information such as:

- description
- normalized name
- category
- obligation
- importance
- required experience
- technologies
- constraints

LLM responses are validated against typed schemas before they enter the application workflow.

### Local LLM Integration

The application uses Ollama as the local model runtime.

The generation model is configurable through the application settings. The current Phase-17 parser evaluation uses:

```text
qwen3.5:9b
```

Earlier baselines used `qwen3.5:4b`; those results remain useful as historical system baselines but are not a pure model-independent architecture comparison.

The LLM integration is hidden behind provider interfaces so that the application layer is not directly coupled to Ollama.

The provider implementation includes:

- structured output validation
- configurable timeouts
- retries
- controlled error handling
- deterministic model settings where appropriate

---

## Requirement Extraction Evaluation

Phase 17 introduced a larger, independently labeled system-evaluation dataset with 21 job advertisements covering good, medium, poor, and edge-case fits.

The frozen Requirement Ground Truth V2 contains 738 labeled requirements in total; 718 are SCORE requirements and 20 are REVIEW_ONLY. Ground truth was created independently from parser output. Atomic alignment uses source provenance plus optional `alignment_text` to support multiple independent requirements originating from the same source segment.

The final two-stage parser baseline produced:

| Metric | Final Two-Stage Parser |
| --- | ---: |
| Precision | 0.703 |
| Recall | 0.716 |
| F1 | 0.709 |
| Category Accuracy | 0.827 |
| Obligation Accuracy | 0.798 |
| Hallucinated Requirement Rate | 0.000 |
| Parse Success Rate | 1.000 |
| Source Recall | 0.985 |
| Source Precision | 0.890 |

Aggregate counts:

```text
SCORE ground truth: 718
Predicted requirements: 731
True positives: 514
False positives: 217
False negatives: 204
Successful parses: 21 / 21
```

The previous full one-shot baseline used `qwen3.5:4b` and achieved:

| Metric | One-Shot Baseline | Final Two-Stage |
| --- | ---: | ---: |
| Precision | 0.819 | 0.703 |
| Recall | 0.503 | 0.716 |
| F1 | 0.623 | 0.709 |
| Category Accuracy | 0.809 | 0.827 |
| Obligation Accuracy | 0.970 | 0.798 |
| Source Recall | 0.976 | 0.985 |

The two-stage design materially improves atomic recall and overall F1, at the cost of lower precision and lower obligation accuracy. Because the historical one-shot baseline used a different model size, this comparison represents an **old-system vs. new-system** comparison rather than a perfectly isolated architecture A/B test.

The central architectural finding is that source discovery is no longer the dominant bottleneck: almost all relevant source segments are found. The remaining errors are primarily caused by atomic interpretation and classification inside those segments.

Evaluation command:

```bash
python scripts/evaluate_requirement_parser.py
```

---

## Evidence Retrieval

Three retrieval strategies are implemented.

### Keyword Retrieval

`KeywordEvidenceRetriever`

The original retrieval baseline uses deterministic keyword matching including:

- normalized terms
- technology matching
- aliases
- German/English normalization
- weighted keyword signals

It remains available as a baseline and debugging tool.

### Vector Retrieval

`PgVectorEvidenceRetriever`

Semantic retrieval uses local embeddings stored in PostgreSQL through pgvector.

Embedding model:

```text
qwen3-embedding:0.6b
```

Embedding dimensions:

```text
1024
```

Evidence text is generated deterministically before embedding.

Only semantically useful fields are embedded, while technical identifiers and persistence metadata are excluded.

Vector retrieval uses:

```text
Exact Cosine Distance Search
```

No approximate nearest-neighbor index is used.

### Hybrid Retrieval

The production analysis workflow uses:

```text
HybridEvidenceRetriever
```

It combines:

```text
KeywordEvidenceRetriever
+
PgVectorEvidenceRetriever
```

through Reciprocal Rank Fusion.

Current configuration:

```text
RRF_K = 60
```

Raw keyword and vector scores are intentionally not added because both retrieval methods use different score scales.

The fusion is based on ranking positions instead.

---

## Retrieval Evaluation

Two retrieval baselines are retained because they answer different questions.

### Phase-14 Retrieval Baseline

The original production-selection benchmark used:

```text
20 manually labeled JobRequirements
```

Ground-truth evidence was defined independently from the retrieval results.

Results:

| Retriever | Recall@5 | Precision@5 | MRR | Hit@5 |
| --- | ---: | ---: | ---: | ---: |
| Keyword | 0.762 | 0.453 | 0.800 | 0.850 |
| Vector | 0.858 | 0.330 | 0.975 | 1.000 |
| Hybrid | **0.925** | 0.360 | 0.908 | **1.000** |

Hybrid retrieval was selected as the production default because candidate generation prioritizes recall.

### Phase-17 Retrieval Evaluation

Phase 17 introduced a broader 50-case retrieval dataset covering all 21 system jobs.

Of the 50 cases:

```text
41 positive retrieval cases
9 deliberate no-evidence cases
97 manually labeled relevant evidence links
```

Top-5 / Top-10 results:

| Retriever | Recall@5 | Precision@5 | MRR | Hit@5 | Recall@10 | Precision@10 | Hit@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Keyword | 0.189 | 0.110 | 0.148 | 0.244 | 0.244 | 0.117 | 0.317 |
| Vector | **0.474** | **0.190** | **0.506** | **0.659** | **0.742** | **0.159** | 0.927 |
| Hybrid | 0.467 | 0.176 | 0.499 | 0.634 | 0.512 | 0.152 | 0.683 |

The main Phase-17 retrieval finding is that the current vector retriever performs better on the broader and harder dataset, especially when candidate depth increases from 5 to 10.

A weighted-RRF evaluation-only experiment with vector weights 2:1, 3:1 and 4:1 did not show a sufficiently strong advantage over vector-only retrieval to justify production complexity.

The production `HybridEvidenceRetriever` therefore remains unchanged for now. The Phase-14 and Phase-17 datasets are different benchmarks and should not be treated as a direct A/B comparison.

---

## Vector Search Design

The expected evidence corpus is small, currently consisting of only a few dozen evidence entries.

For this reason the system deliberately uses:

```text
Exact Vector Search
```

instead of approximate nearest-neighbor indexes.

Not currently used:

- HNSW
- IVFFlat
- ANN tuning
- similarity thresholds
- vector metadata pre-filtering

The additional complexity would currently provide no meaningful performance advantage.

---

## Evidence Indexing

Evidence embedding generation is an explicit process.

```text
CandidateProfile
      |
      v
EvidenceEmbeddingTextBuilder
      |
      v
EmbeddingProvider
      |
      v
1024-dimensional embedding
      |
      v
PostgreSQL / pgvector
```

Evidence embeddings are stored separately from the domain evidence itself.

This allows different embedding models to coexist without coupling vector representations to the core domain model.

Indexing is intentionally not triggered automatically by:

- profile persistence
- job analysis
- API requests

This keeps persistence and AI infrastructure concerns separated.

---

## Evidence Matching

Retrieval only identifies potentially relevant evidence.

A high vector similarity does not automatically mean that a job requirement is fulfilled.

The downstream matching layer determines the actual relationship between a requirement and retrieved evidence.

Possible validation states include:

- `VERIFIED`
- `PARTIALLY_VERIFIED`
- `INFERRED`
- `UNSUPPORTED`
- `CONFLICTING`

This separation prevents retrieval scores from being treated as factual proof.

### Phase-17 Matching Evaluation

Matching was evaluated on the same 50-case manually labeled dataset.

The first run used oracle candidates: the matcher received exactly the manually labeled relevant evidence. This isolates matcher quality from retrieval quality.

| Candidate Source | Status Accuracy | Unsupported Match Rate | Parse Errors | Execution Errors |
| --- | ---: | ---: | ---: | ---: |
| Oracle | **0.620** | 0.000 | 0 | 0 |
| Vector Top-5 | 0.560 | 0.674 | 0 | 0 |
| Hybrid Top-5 | 0.540 | **0.619** | 0 | 0 |

The oracle run showed that the matcher is technically stable and identifies unsupported cases reliably, but tends to rate positive evidence somewhat optimistically. In particular, the positive status boundaries between `VERIFIED`, `PARTIALLY_VERIFIED`, and `INFERRED` are not yet sharply calibrated.

With real retrieval candidates, Vector and Hybrid are close downstream. Vector has slightly higher Status Accuracy, while Hybrid has a somewhat lower strict Unsupported Match Rate. The difference is not strong enough to justify changing the production retriever solely from this benchmark.

The current Unsupported Match Rate is intentionally strict: a positive match is counted as unsupported when any used evidence ID is outside the manually labeled relevant-evidence set. It therefore also penalizes plausible additional evidence that was not included in the manual ground truth.

Further matcher prompt tuning is intentionally deferred until system-level usage shows that the current optimistic calibration materially affects decisions.

---

## Fit Scoring and Recommendation

Validated requirement matches are passed into deterministic scoring logic.

The application calculates:

- requirement-level results
- score components
- hard blockers
- overall fit score
- recommendation

Recommendations are therefore based on structured evidence and deterministic business logic rather than directly asking the LLM for a final suitability score.

---

## FastAPI

The application exposes its functionality through FastAPI.

The API includes:

- health endpoint
- readiness endpoint
- job analysis endpoint
- persisted analysis retrieval

The readiness check verifies access to the persistence layer.

FastAPI acts primarily as the external interface to the application layer. Business logic remains outside the API routes.

---

## PostgreSQL Persistence

Application state is persisted using PostgreSQL.

Persistence currently includes entities such as:

- candidate profiles
- evidence items
- jobs
- job requirements
- analyses
- analysis scores
- requirement matches
- match evidence
- evidence embeddings

Technology stack:

```text
PostgreSQL
SQLAlchemy 2.x
psycopg
Alembic
pgvector
```

Repository ports keep the application and domain layers independent from SQLAlchemy.

---

## Database Migrations

Database schema changes are managed through Alembic.

This includes:

- initial relational persistence models
- analysis persistence
- evidence relationships
- pgvector extension support
- evidence embedding storage

Database migrations are version controlled and reproducible.

---

## Local Container Runtime

The application can be started as a reproducible local service stack with Docker Compose.

Current runtime architecture:

```text
Windows Host
│
├── Ollama
│   ├── generation model configured via environment
│   │   └── Phase-17 evaluation: qwen3.5:9b
│   └── qwen3-embedding:0.6b
│
└── Docker Compose
    ├── postgres
    │   └── PostgreSQL 16 + pgvector
    ├── migrate
    │   └── alembic upgrade head
    ├── api
    │   └── FastAPI / Uvicorn
    ├── prometheus
    │   └── metrics scraping / time-series storage
    └── grafana
        └── provisioned observability dashboard
```

The API container reaches Ollama on the Windows host through:

```text
http://host.docker.internal:11434
```

The API reaches PostgreSQL through the Compose service name:

```text
postgres:5432
```

### Docker Image

The API image uses:

- `python:3.12-slim`
- `libpq5` as the required PostgreSQL runtime library
- a non-root application user
- environment-based configuration
- a dedicated `.dockerignore`
- no candidate profile or `.env` secrets baked into the image

A multi-stage build was evaluated but intentionally not introduced. The current image does not require a large compiler or build toolchain, so a second build stage would add complexity without a meaningful runtime-image benefit.

### Docker Compose Services

The Compose stack contains five responsibilities:

```text
postgres
→ persistent PostgreSQL + pgvector service

migrate
→ one-shot Alembic migration job

api
→ long-running FastAPI service and /metrics endpoint

prometheus
→ scrapes api:8000/metrics every 15 seconds and stores time-series metrics

grafana
→ provisioned dashboards backed by Prometheus
```

Prometheus persists its time-series data in `prometheus_data`. Grafana persists its local state in `grafana_data`; its Prometheus data source and the `Application Agent - Overview` dashboard are provisioned from version-controlled files under `grafana/`.

Startup ordering is explicit:

```text
PostgreSQL healthy
→ migrations completed successfully
→ API starts
```

PostgreSQL data is stored in the named volume:

```text
postgres_data
```

The candidate profile is mounted read-only at runtime instead of being copied into the image.

### Health and Readiness

Docker health checks are configured for both PostgreSQL and the API.

Application endpoints remain separated by purpose:

```text
GET /health
→ process liveness

GET /ready
→ application readiness including PostgreSQL connectivity
```

### Common Local Commands

Validate the Compose configuration:

```bash
docker compose --env-file .env.docker config
```

Build and start the stack:

```bash
docker compose --env-file .env.docker up -d --build
```

Inspect all services, including the completed migration job:

```bash
docker compose --env-file .env.docker ps --all
```

Follow API logs:

```bash
docker compose --env-file .env.docker logs -f api
```

Stop and remove containers while preserving database data:

```bash
docker compose --env-file .env.docker down
```

`docker compose down -v` is intentionally not part of the normal workflow because it also removes the PostgreSQL volume.

### Container Verification

The Docker setup has been verified end-to-end:

```text
HTTP request
→ FastAPI container
→ Ollama on Windows host
→ analysis workflow
→ PostgreSQL + pgvector container
→ persisted analysis
```

A persisted analysis remained available after the Compose containers were removed and recreated, confirming that database state is stored in the named volume rather than in the disposable container filesystem.

---

## Observability

Phase 18 establishes a production-oriented observability baseline without coupling observability concerns to domain logic.

### Structured Logging and Correlation

Application events use structured logging through `structlog` on top of Python logging.

The logging context supports:

- `request_id` at the HTTP boundary
- `job_id` across the complete analysis path
- `analysis_id` in the persisted analysis path
- model and prompt metadata
- stable success, retry, failure, and schema-validation events

`X-Request-ID` is accepted when valid and otherwise generated by the API middleware. Context is isolated through `contextvars` and cleaned up after successful and failed operations.

Sensitive payloads are intentionally excluded from normal logs. In particular, the system does not log raw prompts, job text, candidate-profile content, raw model output, validation payloads, secrets, or chain-of-thought content.

### Component Timing and LLM Observability

Major operational boundaries use monotonic `time.perf_counter()` timing.

Measured areas include:

- HTTP requests
- complete analyses
- requirement parsing
- LLM operations
- embedding operations
- hybrid retrieval
- persistence operations

Ollama timing and token metadata are recorded separately when available, including prompt-evaluation and generation durations and token counts. Retry attempts expose attempt duration while logical provider operations expose total duration including retries.

`analyze.completed` also records safe per-analysis summaries such as model/embedding call counts, retry count, deterministic score components, recommendation, and human-review counts/categories.

Structured-output validation failures emit the dedicated event:

```text
llm.schema_validation.failed
```

with safe model, prompt-version, and error-class metadata only.

### Prometheus Metrics

The API exposes:

```text
GET /metrics
```

using `prometheus-client`.

Metrics include counters and histograms for:

- analyses and failures
- LLM requests, retries, failures, and token counts
- embedding requests, retries, and failures
- retrieval operations and failures
- persistence operations and failures
- component latency

Metric labels are deliberately low-cardinality (`model`, `operation`, `retriever`, `status`). Correlation IDs, job IDs, analysis IDs, requirement IDs, free error text, scores, recommendations, and private content are not used as Prometheus labels.

Prometheus runs as a separate Compose service, scrapes `api:8000/metrics` every 15 seconds, and persists time-series data in the `prometheus_data` named volume.

Local Prometheus UI:

```text
http://localhost:9090
```

### Grafana

Grafana runs as a separate Compose service and uses Prometheus through:

```text
http://prometheus:9090
```

The data source and dashboard are fully provisioned from the repository. The initial dashboard is:

```text
Application Agent - Overview
```

It contains four stat panels for analysis/LLM counters and five time-series panels for analysis, LLM, embedding, retrieval, and persistence latency.

Local Grafana UI:

```text
http://localhost:3000
```

Grafana and Prometheus were implemented in Phase 18 rather than left as optional future additions. OpenTelemetry/tracing remains intentionally optional and is not part of the current baseline.


---

## Tool Interfaces

Phase 19 exposes stable workflow capabilities through a framework-neutral, explicitly allowlisted tool layer. The tool layer does not replace the existing application or domain logic; it provides a validated boundary that a controlled agent can use in Phase 20.

The common tool contract provides:

- a stable tool name
- a short description
- a Pydantic input model
- a Pydantic output model
- a typed `execute()` method
- JSON Schema metadata derived directly from the Pydantic models

`ToolRegistry` acts as the explicit allowlist. Only registered tool instances can be discovered or invoked. Unknown names and duplicate registrations are rejected through stable application errors. The registry performs generic Pydantic validation for raw invocation arguments and validates the declared output contract before returning a tool result.

The Phase-19 catalog contains exactly eight tools:

```text
load_candidate_profile
parse_job_advertisement
search_candidate_evidence
match_requirement
validate_claims
calculate_fit_score
save_analysis
request_human_review
```

The tools are deliberately thin adapters over existing capabilities:

```text
load_candidate_profile     -> ProfileRepository
parse_job_advertisement    -> RequirementParser
search_candidate_evidence  -> RetrievalProvider
match_requirement           -> EvidenceMatcher
validate_claims             -> ClaimValidator
calculate_fit_score         -> FitScorer
save_analysis               -> SaveAnalysisUseCase
request_human_review        -> HumanReviewRequest
```

Important Phase-19 boundaries:

- no dynamic imports, `eval`, arbitrary callables, shell access, raw SQL, or unrestricted filesystem access
- no global registry or import-time registration side effects
- no tool-specific business logic duplicated from parser, retrieval, matching, validation, or scoring
- retrieval tool depth is validated independently from matcher depth: retrieval supports up to 10 candidates, while the matcher accepts at most 5 evidence candidates
- `save_analysis` does not access repositories directly; persistence orchestration is shared through `SaveAnalysisUseCase`
- `request_human_review` creates a typed `HumanReviewRequest` only; it does not mutate agent state, persist a review queue, or send messages
- claim validation still returns `APPROVED`, `HUMAN_REVIEW_REQUIRED`, or `REJECTED`; the existing deterministic workflow remains responsible for fail-closed handling of rejected claims

The generic invocation boundary accepts a registered tool name plus raw argument data, validates the data with the tool's declared Pydantic input model, executes the tool, and validates the output model. Tool execution errors remain distinguishable from tool input/output validation errors.

Phase 19 intentionally does **not** implement agent planning, tool selection, `AgentState`, loop limits, stopping conditions, or autonomous retries. Those responsibilities belong to Phase 20.

---

## Continuous Integration

GitHub Actions provides the automated CI baseline for the project.

The workflow is triggered by:

- pushes,
- pull requests,
- manual `workflow_dispatch` runs.

The current CI structure separates code quality and container build validation:

```text
GitHub Push / Pull Request
        |
        v
quality
  |-- Python 3.12 + pip dependency cache
  |-- Ruff format check
  |-- Ruff lint
  |-- mypy
  |-- PostgreSQL 16 + pgvector service
  `-- pytest including PostgreSQL/pgvector integration tests
        |
        v
docker-build
  `-- docker build
```

The `quality` and `docker-build` jobs are currently separate and independent. This keeps test/quality failures and container-build failures visible as distinct CI responsibilities.

The Python setup uses the built-in pip cache from `actions/setup-python`, keyed through `pyproject.toml`. The cache reduces repeated dependency downloads while dependency installation still runs on every fresh CI runner.

The PostgreSQL/pgvector integration tests run against an ephemeral `pgvector/pgvector:pg16` service container. `TEST_DATABASE_URL` is supplied only to the pytest step. The database uses CI-only credentials and is discarded with the runner after the job.

The workflow uses minimal repository permissions (`contents: read`) and does not contain production secrets.

CI intentionally does not run the local Ollama smoke tests. Model-dependent tests use fakes or controlled fixtures; real Ollama checks remain local integration/E2E validation.

During the first CI runs, two hidden local dependencies were exposed and corrected:

- API validation tests unintentionally resolved production database dependencies; they now use dependency overrides consistently.
- candidate-profile data-quality tests depended on the private local profile file. Those checks were moved out of normal pytest execution into `scripts/validate_candidate_profile.py`.

---

## Error Handling

External and infrastructure failures are translated into stable application-level errors.

Examples include:

- model unavailable
- model timeout
- invalid structured LLM output
- invalid embedding output
- database unavailable
- persistence failures
- missing resources

Raw infrastructure exceptions should not leak through the public application boundaries.

---

## Technology Stack

### Application

- Python 3.12
- FastAPI
- Pydantic
- Pydantic Settings

### AI / ML

- Ollama
- qwen3.5:9b for the current Phase-17 parser baseline
- qwen3-embedding:0.6b
- structured LLM outputs
- semantic retrieval
- hybrid retrieval
- Reciprocal Rank Fusion

### Data

- PostgreSQL
- pgvector
- SQLAlchemy 2.x
- psycopg
- Alembic

### Infrastructure

- Docker
- Docker Compose
- PostgreSQL container based on `pgvector/pgvector:pg16`
- named volumes
- container health checks
- one-shot Alembic migration service
- GitHub Actions CI
- ephemeral PostgreSQL/pgvector CI service

### Quality

- pytest
- mypy
- Ruff
- integration tests
- real PostgreSQL tests
- retrieval evaluation
- automated GitHub Actions quality checks
- Docker build validation

---

## Testing Strategy

The project contains several testing levels.

### Unit Tests

Used for deterministic application and domain behavior such as:

- scoring
- matching
- validation
- text builders
- retrieval fusion
- evaluation metrics
- provider error handling

External infrastructure is replaced by fakes or stubs where appropriate.

### PostgreSQL Integration Tests

Persistence functionality is tested against a real PostgreSQL instance.

These tests cover topics including:

- repositories
- schema behavior
- foreign keys
- uniqueness
- pgvector storage
- cosine-distance search
- transaction behavior

In GitHub Actions, these tests run against an ephemeral `pgvector/pgvector:pg16` service with an explicit `TEST_DATABASE_URL`, so the database-dependent tests are executed rather than skipped.

### Local Candidate Profile Validation

The private candidate profile is intentionally not required by normal CI tests. Profile-specific data-quality checks are executed locally through:

```bash
python scripts/validate_candidate_profile.py
```

This keeps CI reproducible without publishing private candidate-profile data.

### Real AI Smoke Tests

Selected integration paths are additionally verified using a real local Ollama instance.

Examples include:

- structured LLM generation
- embedding generation
- evidence indexing
- vector retrieval
- hybrid retrieval

### End-to-End Analysis

The complete application workflow can be exercised from job input through:

```text
Requirement Extraction
→ Retrieval
→ Matching
→ Validation
→ Scoring
→ Recommendation
→ Persistence
```

### System Evaluation

Phase 17 adds a dedicated regression/evaluation layer above normal unit and integration tests.

The evaluation covers the complete workflow:

```text
Job Advertisement
→ Requirement Extraction
→ Retrieval
→ Matching
→ Validation
→ Scoring
→ Recommendation
```

The final Phase-17 full-system dataset contains 21 manually reviewed job advertisements with independent expected recommendations:

```text
APPLY:    7
CONSIDER: 12
SKIP:     2
```

The first complete system run produced:

| Metric | Result |
| --- | ---: |
| Successful Cases | 21 / 21 |
| Recommendation Accuracy | 0.381 |
| Hard-Blocker Exact-Set Rate | 0.667 |
| Unsupported Claim Rate | 0.733 |
| Schema Validation Rate | 1.000 |
| Mean Runtime | 483.6 s |
| Mean Logical Model Calls | 75.2 |

Total runtime was about 10,156 seconds, or roughly 2 hours and 49 minutes, for all 21 analyses.

Recommendation Accuracy must be interpreted together with the confusion pattern. All 13 incorrect recommendations were adjacent-class errors:

```text
APPLY    → CONSIDER: 6
CONSIDER → APPLY:    3
CONSIDER → SKIP:     3
SKIP     → CONSIDER: 1
```

There were no direct `APPLY ↔ SKIP` errors. The current system is therefore more strongly affected by recommendation calibration than by completely inverted suitability decisions.

Hard-blocker metrics are currently only weakly informative because the manually labeled full-system ground truth contains no confirmed positive hard-blocker cases. Several predicted location, travel, or employment conditions are unresolved rather than truly confirmed blockers.

The Unsupported Claim Rate is also intentionally conservative. A claim is counted as unsupported when requirement alignment fails or when any used evidence lies outside the manually labeled supporting-evidence set. The metric therefore combines real support problems with alignment limitations and incomplete manual evidence coverage; it must not be interpreted as a literal hallucination rate.

The full-system runner is treated as a long-running evaluation workflow. Phase-17 closure adds checkpointing and `--resume` support so completed cases can be retained and reused after an interrupted run.

Evaluation data used during parser and downstream tuning is a development benchmark. A fresh unseen holdout set should be created before making final generalization claims.


### Container Smoke Tests

The Docker/Compose runtime has been verified for:

- reproducible API image build
- non-root API runtime
- PostgreSQL + pgvector startup
- database health checks
- automatic Alembic migrations through the dedicated `migrate` service
- API health checks
- `/health` and `/ready` responses
- complete HTTP analysis and persistence flow
- persisted analysis retrieval
- PostgreSQL volume persistence across container recreation

---

## Quality Checks

The standard local quality checks are:

```bash
ruff format .
ruff check .
mypy src tests scripts
pytest -v
git diff --check
```

The project aims to keep all checks green before changes are committed.

CI runs the non-mutating format check:

```bash
ruff format --check .
```

PostgreSQL/pgvector integration tests require `TEST_DATABASE_URL`. Locally they are intentionally skipped when it is absent. GitHub Actions provides the variable together with an ephemeral pgvector-enabled PostgreSQL service, so those tests run fully in CI.

---

## Current Project Status

The core application architecture and the first production-oriented infrastructure layers are implemented.

Completed areas include:

- Python project structure
- domain models
- provider abstractions
- local Ollama integration
- structured LLM outputs
- requirement extraction
- keyword retrieval
- evidence matching
- claim validation
- deterministic scoring
- recommendations
- application use cases
- FastAPI
- PostgreSQL persistence
- SQLAlchemy repositories
- Alembic migrations
- pgvector
- local embedding generation
- evidence indexing
- exact vector retrieval
- hybrid retrieval
- retrieval evaluation
- production selection of Hybrid Retrieval
- Dockerfile for the FastAPI application
- non-root container execution
- Docker Compose service orchestration
- PostgreSQL + pgvector container runtime
- automatic Alembic migration service
- Docker health checks for PostgreSQL and API
- persistent PostgreSQL named volume
- read-only candidate-profile bind mount
- host-to-container Ollama integration through `host.docker.internal`
- verified containerized end-to-end analysis and persistence
- GitHub Actions CI on push and pull request
- automated Ruff format/lint and mypy checks
- automated pytest execution with real PostgreSQL/pgvector service
- Docker image build validation in a separate CI job
- minimal CI repository permissions
- frozen Requirement Ground Truth V2 across 21 system-evaluation cases
- atomic Requirement Parser evaluator with source coverage metrics
- two-stage batched Requirement Parser V2
- recall-oriented source selection with deterministic source provenance
- batched atomic requirement extraction with configurable batch size
- completed 21-case Requirement Extraction baseline for Phase 17
- completed 50-case Retrieval Evaluation V2
- completed weighted-RRF evaluation-only experiment
- completed 50-case Matching Evaluation V1 with Oracle, Vector Top-5, and Hybrid Top-5 candidates
- completed 21-case Full-System Evaluation V1
- reproducible evaluation result JSONs with runtime and model-call metrics
- checkpoint/resume support for the long-running full-system evaluator
- structured JSON/console logging with correlation context
- request, job, and persisted-analysis correlation IDs
- component and provider timing with Ollama timing/token metadata
- safe analysis completion summaries and schema-validation events
- Prometheus application metrics and `/metrics`
- Prometheus Compose service with persistent time-series storage
- provisioned Grafana data source and `Application Agent - Overview` dashboard
- framework-neutral `Tool` protocol and `ToolDefinition` metadata
- explicit `ToolRegistry` allowlist with generic Pydantic invocation validation
- complete eight-tool Phase-19 catalog
- safe profile-loading, parsing, retrieval, matching, claim-validation, scoring, persistence, and human-review tool interfaces
- `SaveAnalysisUseCase` shared by the existing persistence workflow and `save_analysis` tool
- typed `HumanReviewRequest` without premature review-queue or agent-state coupling

Phases 17 through 21 are complete. The system now combines the frozen evaluation baseline, local observability, the allowlisted tool layer, Controlled Agent Workflow Baseline V1, and the six-case Agent Evaluation V1 development comparison. Phase 22 Application Strategy & Report Generation is the next engineering block.

Latest local validation after Phase 21:

```text
ruff format .:              passed (238 files unchanged)
ruff check .:               passed
mypy src tests scripts:     passed (233 files)
pytest -v:                 576 passed, 20 skipped, 1 warning
git diff --check:           passed
```

The 20 PostgreSQL integration tests were skipped because `TEST_DATABASE_URL` was not set. The warning is the existing Starlette/httpx deprecation. Real PostgreSQL/pgvector retrieval was exercised by the paired evaluation; this does not replace the skipped integration tests. The evaluation report and `REQUIREMENTS.md` are local artifacts covered by the repository's existing ignore rules.

Historical local validation after Phase 20:

```text
ruff format/check .:        passed
ruff check .:               passed
mypy src tests scripts:     passed (226 files)
pytest -v:                   518 passed, 20 skipped
PostgreSQL integration:     20 passed
Docker Compose config:      passed
git diff --check:           passed
```

---

## Roadmap

The project roadmap is now split into a **product/agent track** and a later **optional platform track**. The immediate priority is to turn the evaluated analysis core into a useful controlled application rather than adding infrastructure that the current single-user local system does not need.

### Phase 15 — Docker

Completed.

### Phase 16 — CI

Completed.

### Phase 17 — Evaluation

Completed as Evaluation Baseline V1.

Key frozen results include:

```text
Requirement Parser F1:           0.709
Vector Recall@10:                0.742
Oracle Matcher Status Accuracy:  0.620
Full-System Recommendation Acc.: 0.381
Schema Validation Rate:          1.000
```

The existing 21 system jobs and 50 downstream cases are development benchmarks. A fresh unseen holdout is required for new generalization claims.

### Phase 18 — Observability

Completed as Observability Baseline V1.

Structured logs, correlation context, component timing, Prometheus metrics, persistent Prometheus scraping, and a provisioned Grafana dashboard are implemented.

### Phase 19 — Tool Interfaces

Completed.

Phase 19 adds a framework-neutral tool contract, an explicit allowlisted `ToolRegistry`, generic Pydantic input/output validation, and exactly eight registered capabilities:

```text
load_candidate_profile
parse_job_advertisement
search_candidate_evidence
match_requirement
validate_claims
calculate_fit_score
save_analysis
request_human_review
```

Tool adapters reuse the existing application/domain capabilities instead of duplicating business rules. The registry exposes only declared tool metadata and registered capabilities; dynamic imports, arbitrary callables, shell access, raw SQL, and unrestricted filesystem access are not available.

### Phase 20 — Controlled Agent Workflow

Completed as Controlled Agent Workflow Baseline V1.

The workflow uses an explicit immutable `AgentState`, per-requirement `RequirementProgress`, an authoritative `AgentStateMachine`, and an `AgentExecutionPolicy` backed by payload-free `ToolCallHistory`. The controlled `LLMAgentPlanner` receives only Python-generated local `action_n` references. It cannot supply tool names, real requirement IDs, or tool arguments. Python resolves the selected action, constructs all typed arguments, reauthorizes the call, and invokes the explicit eight-tool `ToolRegistry`.

The `AgentOrchestrator` supports single steps and complete runs. Successful calls cannot be repeated, while technical failures permit at most one deterministic retry of the same `AgentActionCandidate` without another planner decision. A successful tool call followed by output-processing failure is never retried. The dynamic emergency limit remains `8 + 7 * requirement_count`; no independent runner counter or arbitrary iteration cap exists.

`REJECTED` terminates fail-closed before scoring and persistence. `HUMAN_REVIEW_REQUIRED` creates one typed review request per affected requirement without blocking processing of other requirements and produces `COMPLETED_WITH_REVIEW`. Both deterministic and agentic workflows share `AnalysisFinalizer`, preserving the existing blocker, scoring, and recommendation semantics.

The reusable production composition builds the configured Ollama provider, parser, hybrid retrieval, matching, validation, scoring, finalization, persistence, all eight tools, planner, policy, state machine, and orchestrator without a global tool registry. A local end-to-end entry point is available:

```powershell
python scripts/run_agent_analysis.py data/jobs/example.txt --profile-id <persisted-profile-id>
```

It uses the configured local Ollama and PostgreSQL/pgvector services and prints only compact run metadata. Structured `agent.run.*`, `agent.tool.*`, retry, and planner-failure events are complemented by low-cardinality Prometheus run, tool-call, and duration metrics.

The Phase-20 completion smoke test exercised the complete production path with local Ollama and PostgreSQL: 28 requirements, 88 successful tool calls, zero retries, terminal `COMPLETED`, score 58.51, recommendation `CONSIDER`, no human-review requests, and successful analysis persistence. This is an integration result, not an agent-quality claim.

Known Baseline V1 limits:

- no persisted or resumable `AgentState`/`AgentRunContext`
- no human-review queue or resume after a review decision
- no Agent API endpoint
- Phase 21 adds a six-case development comparison against the deterministic workflow; no holdout/generalization claim
- a local end-to-end smoke test verifies integration, not semantic agent quality

### Phase 21 — Agent Evaluation V1

Completed on 2026-09-11 as a fixed six-case **development comparison**, with one deterministic and one agent run for each of `eval_job_001`, `eval_job_003`, `eval_job_005`, `eval_job_011`, `eval_job_018`, and `eval_job_021`. This is not a new holdout and supports no generalization or agent-superiority claims.

The runner uses current case texts, identical profile content and model settings, and one read-only PostgreSQL/pgvector snapshot. The agent executes the real `SaveAnalysisUseCase` with evaluation-only in-memory repositories. Workflow-level atomic checkpoints preserve completed attempts, including failures, and reject incompatible resume fingerprints. Production workflow, prompt, retrieval, scoring, and guardrail behavior was not changed.

Measured results:

- 6/6 complete agent runs, all `COMPLETED`; zero technical failures, tool retries, planner errors, policy rejections, tool-validation failures, loop-limit events, or rejected-claim guardrail violations.
- No `REJECTED` or human-review events occurred. These exceptional paths remain covered by targeted unit tests; the real run does not demonstrate their activation or establish a general safety guarantee.
- 6/6 comparable pairs and identical recommendations; mean absolute score difference 0.6467 points, maximum 1.35 points.
- Agent tool calls: 672 total, 112 mean, 208 maximum. All were successful.
- Mean runtime: deterministic 524.08 s, agent 968.20 s; agent overhead +444.12 s (+84.74%, ratio of mean runtimes).
- Mean logical LLM calls: deterministic 40.67, agent 152.67. The agent adds 112 planner calls per case on average; analysis LLM and embedding counts match per case. Mean embedding calls: 36 for both workflows. No HTTP-retry metric is included.

The agent is technically stable and sufficiently close to the deterministic reference on this selection, but adds substantial orchestration cost without demonstrated semantic benefit. No further agent optimization is required before Phase 22; this conclusion does not establish interactive latency suitability or justify replacing the deterministic reference workflow. Fixed execution order, possible loading/cache effects, and one run per workflow limit performance interpretation.

[Raw paired results](data/evaluations/agent/agent_evaluation_v1_development_20260911.json), [measured aggregates](data/evaluations/agent/agent_evaluation_v1_development_20260911_summary.json), and the [full per-case report and Phase-21 decision](data/evaluations/agent/agent_evaluation_v1_development_20260911_report.md) document the actual run.

### Phase 22 — Application Strategy and Report Generation

Turn the analysis result into a useful application strategy while staying evidence-bound.

Planned outputs include:

- strongest verified positioning points
- relevant gaps and risks
- transfer arguments for inferred experience
- interview preparation topics
- CV emphasis recommendations
- completed positioning strategy and final report generation

### Phase 23 — Application Document Agent

Generate application documents from approved evidence and reusable content blocks.

Planned capabilities:

- select evidence-backed CV content for a specific job
- compose a tailored CV from approved building blocks
- draft an evidence-based cover letter
- preserve VERIFIED / PARTIALLY_VERIFIED / INFERRED distinctions
- require human approval before final use
- prevent unsupported skills or experience from being introduced during generation

### Phase 24 — Web UI

Build a practical user interface over existing Application/API boundaries.

Planned functions include:

- paste/import a job advertisement
- select a candidate profile
- start analysis
- inspect evidence per requirement
- resolve human-review items
- view fit, strengths, gaps, and risks
- generate/export application documents
- compare or reopen previous analyses

The UI contains no independent business logic.

### Phase 25 — Job Discovery Agent

Add a separate responsibility for discovering or importing relevant job advertisements and handing normalized candidates to the existing analysis system.

The initial design should prefer defined sources and controlled imports over unrestricted web crawling. Deduplication, source provenance, filtering, and handoff to the analysis agent are explicit responsibilities.

### Phase 26 — Model Evaluation V2

Compare local models across the now broader real application workload, including:

- requirement extraction
- evidence matching
- tool selection
- controlled agent execution
- application strategy
- CV/cover-letter generation quality
- structured-output reliability
- runtime and hardware usage

Model changes remain evidence-driven rather than based only on perceived quality.

### Optional Platform Track

Kubernetes, Terraform, and release/CD work are intentionally deferred until there is a concrete deployment need.

Possible later stages:

- define a real deployment target
- version and publish application images
- local Kubernetes demonstration if orchestration provides learning value
- Terraform only for infrastructure that actually exists and needs reproducible management
- deployment/rollback automation when there is a real release destination

For the current single-user local application, Kubernetes and Terraform are not product requirements.

---

## Known Limitations

The current evaluation intentionally records remaining weaknesses instead of hiding them through job-specific heuristics.

### Requirement Extraction

- **Precision remains lower than the historical one-shot parser.** The final two-stage run produced 217 false positives. Recall-oriented source discovery can admit introductory, contextual, or borderline requirement-like segments that Stage 2 then turns into requirements.
- **Atomic extraction is not fully stable.** Some compound requirements are still under-atomized, while alternatives or lists can occasionally be over-atomized.
- **Obligation classification is currently the largest classification regression.** Obligation Accuracy is about 0.798, below the historical one-shot baseline. In particular, MUST requirements can be classified as PREFERENCE, RESPONSIBILITY, or INFORMATIONAL. This matters because obligation influences importance, scoring, and potentially hard-blocker behavior.
- **Category classification is good but imperfect.** Typical ambiguity remains between TECHNOLOGY, EXPERIENCE, DOMAIN_KNOWLEDGE, RESPONSIBILITY, and SOFT_SKILL.
- **Source-language adherence is imperfect.** The model can still translate `normalized_name` even when the prompt asks it to preserve the source language.
- **Batch composition can influence LLM output.** Changing the source-selection result changes which segments appear together in a Stage-2 batch, which can change atomic extraction or classification even with temperature 0.0.
- **The 21 evaluation cases are now a development benchmark.** They were used during parser tuning, so final claims about generalization require a new unseen holdout dataset.

### Retrieval, Matching, and Full-System Evaluation

- **Phase-17 retrieval quality depends strongly on candidate depth.** Vector Hit@5 is 0.659 but Hit@10 reaches 0.927 on positive cases. The production matcher currently accepts at most five evidence candidates, so this additional retrieval recall cannot yet be consumed directly without changing matcher execution.
- **The production Hybrid retriever is no longer the strongest retriever on the broader Phase-17 dataset.** Vector performs better on most retrieval metrics, but downstream Vector Top-5 and Hybrid Top-5 matching results are close enough that no production switch was justified.
- **Matcher status calibration is optimistic.** Oracle Status Accuracy is 0.620. The matcher distinguishes unsupported cases well but often rates `INFERRED` or `PARTIALLY_VERIFIED` evidence too strongly.
- **Strict Unsupported Match / Claim metrics also penalize incomplete ground truth.** Additional plausible evidence outside the manually labeled support set counts as unsupported. These metrics are useful regression signals but are not literal hallucination rates.
- **Recommendation calibration is conservative.** Full-System Recommendation Accuracy is 0.381, but every error is only one class away from the manual recommendation. There are no direct APPLY-to-SKIP or SKIP-to-APPLY inversions.
- **APPLY is currently difficult to reach.** Of seven manually labeled APPLY cases, only one was predicted as APPLY in the first full-system run.
- **Hard-blocker evaluation lacks positive ground-truth cases.** The current 21-case dataset contains no confirmed expected hard blockers. Recall and F1 therefore do not establish real blocker-detection quality.
- **Location, travel, and employment constraints remain under-modeled.** The system can mark them as unresolved conditions, but the candidate/job domain model cannot yet deterministically resolve many real-world constraints.
- **Full-system execution is expensive.** The first 21-case run required about 2 hours and 49 minutes, averaging 483.6 seconds and 75.2 logical model calls per analysis. Checkpointing and `--resume` are therefore required evaluation infrastructure.
- **The 21 system jobs and 50 downstream cases are development benchmarks.** Final quality claims require an unseen holdout dataset.

Further parser, retriever, matcher, scoring, or recommendation tuning should be justified by new system-level evidence instead of optimizing individual development cases.



### Tool and Agent Boundary

- **Phase 19 provides tools, not autonomous orchestration.** The registry can validate and execute explicitly requested tools, but it does not enforce workflow order or decide which tool should run next.
- **Fail-closed workflow rules still belong to orchestration.** `validate_claims` can return `REJECTED`; the current `AnalyzeJobUseCase` blocks that path. Phase 20 must preserve this invariant so an agent cannot ignore a rejected claim and continue to scoring.
- **Retrieval depth and matcher depth are intentionally different.** Retrieval supports up to 10 candidates, while `EvidenceMatcher` accepts at most 5. A later agent/orchestrator must not assume these limits are interchangeable.
- **Human review is currently a typed request, not a queue.** `request_human_review` creates `HumanReviewRequest`, but persistence, assignment, resolution, and resume semantics are not yet implemented.
- **Tool invocation is framework-neutral.** No Ollama/OpenAI/LangChain-specific tool-calling adapter exists yet; that integration belongs to the controlled agent phase.

---

## Design Principles

The project follows several core principles.

### Evidence over assumptions

The system should prefer:

```text
unknown
```

over unsupported assumptions.

### LLMs are not the business logic

LLMs are used where semantic interpretation is useful.

Deterministic logic is preferred for:

- scoring
- ranking fusion
- blockers
- recommendations
- validation rules

### Infrastructure stays replaceable

Core application logic should not depend directly on:

- Ollama
- PostgreSQL
- FastAPI
- pgvector
- SQLAlchemy

### Evaluation before optimization

More complex components are only adopted when they provide measurable value.

Hybrid retrieval, for example, was selected only after comparison with the original keyword baseline and the standalone vector implementation.

---

## Current Retrieval Configuration

```text
Generation model used for current Phase-17 parser evaluation:
qwen3.5:9b

Embedding model:
qwen3-embedding:0.6b

Embedding dimensions:
1024

Vector database:
PostgreSQL + pgvector

Vector search:
Exact cosine distance

Retrieval variants:
- Keyword
- Vector
- Hybrid

Production retrieval:
HybridEvidenceRetriever

Fusion:
Reciprocal Rank Fusion

RRF_K:
60

Retrieval top-k maximum:
10

Matcher evidence-candidate maximum:
5

ANN index:
None

Similarity threshold:
None

Automatic evidence indexing:
Disabled
```

---

## Development Status

This project is actively under development.

The current implementation establishes the core AI application, retrieval/persistence architecture, reproducible Docker Compose runtime, automated GitHub Actions CI, the Phase-17 evaluation baseline, Phase-18 observability, the Phase-19 framework-neutral tool layer, Phase-20 Controlled Agent Workflow Baseline V1, and the completed Phase-21 development evaluation. The next engineering block is Phase 22 Application Strategy & Report Generation. Product-oriented phases for application strategy, CV/cover-letter generation, a web UI, and job discovery remain prioritized before optional Kubernetes/Terraform work.
