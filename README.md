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

### Historical Phase-14 Baseline

The original retrieval comparison used:

```text
20 manually labeled JobRequirements
```

Ground-truth evidence was defined independently from the retrieval results.

The evaluation uses:

- Recall@5
- Precision@5
- Mean Reciprocal Rank
- Hit Rate@5

Historical results:

| Retriever | Recall@5 | Precision@5 | MRR | Hit@5 |
| --- | ---: | ---: | ---: | ---: |
| Keyword | 0.762 | 0.453 | 0.800 | 0.850 |
| Vector | 0.858 | 0.330 | 0.975 | 1.000 |
| Hybrid | **0.925** | 0.360 | 0.908 | **1.000** |

Hybrid retrieval was selected as the production default at that time because candidate generation prioritizes recall.

Relevant evidence that is missed during retrieval cannot be recovered by downstream matching, while additional irrelevant candidates can still be rejected later by the evidence-matching and validation layers.

This was a system-specific decision based on the smaller Phase-14 dataset. It is not intended as a general claim that hybrid retrieval is always superior, and the results are not directly comparable with Retrieval Evaluation V2.

### Phase-17 Retrieval Evaluation V2

Phase 17.2 uses a broader Retrieval Ground Truth V2:

- 50 independently and manually labeled retrieval cases
- 41 positive cases with at least one relevant evidence item
- independently labeled relevant evidence
- permitted no-evidence cases
- positive-only aggregation for Recall, Precision, Hit Rate, and Missed Evidence Rate

Current Retrieval V2 baseline:

| Retriever | Recall@5 | Precision@5 | MRR | Hit@5 | Recall@10 | Precision@10 | Hit@10 | Missed@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Keyword | 0.189 | 0.110 | 0.148 | 0.244 | 0.244 | 0.117 | 0.317 | 0.683 |
| Vector | **0.474** | **0.190** | **0.506** | **0.659** | **0.742** | **0.159** | 0.927 | **0.073** |
| Hybrid | 0.467 | 0.176 | 0.499 | 0.634 | 0.512 | 0.152 | 0.683 | 0.317 |

Vector retrieval finds at least one relevant evidence item within the top 10 for 38 of 41 positive cases. Eleven of its 14 top-5 misses are recovered within the top 10. For many cases, ranking and candidate depth are therefore the larger issue rather than complete semantic failure.

Only three positive Vector cases remain without relevant evidence at top 10 and are classified as candidate/representation problems:

- `ret17_165`
- `ret17_406`
- `ret17_462`

The main category findings are:

- LANGUAGE: Vector Hit@10 1.000
- TECHNOLOGY: Vector Recall@10 0.907 and Hit@10 1.000
- RESPONSIBILITY: Vector Recall@10 0.731 and Hit@10 0.923
- SOFT_SKILL: Vector Recall@10 0.542 and Hit@10 1.000
- DOMAIN_KNOWLEDGE remains more difficult

Cross-lingual retrieval is generally functional on the current dataset. Language mix is not established as the main cause of remaining errors because an isolated language A/B test has not yet been performed.

### Evaluation-Only Weighted-RRF Experiment

Phase 17.2 also compared Vector-only with weighted RRF variants using a candidate depth of 10 for both sources and `RRF_K = 60`:

| Variant | Recall@5 | Precision@5 | MRR | Hit@5 | Recall@10 | Precision@10 | Hit@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector only | **0.474** | **0.190** | **0.506** | 0.659 | **0.742** | **0.159** | 0.927 |
| Hybrid 1:1 | 0.459 | 0.171 | 0.497 | 0.634 | 0.703 | 0.149 | **0.951** |
| Hybrid Vector:Keyword 2:1 | 0.465 | 0.176 | 0.472 | 0.659 | 0.742 | 0.159 | 0.927 |
| Hybrid Vector:Keyword 3:1 | 0.465 | 0.176 | 0.474 | 0.659 | 0.742 | 0.159 | 0.927 |
| Hybrid Vector:Keyword 4:1 | 0.465 | 0.176 | 0.476 | 0.659 | 0.742 | 0.159 | 0.927 |

Vector-only is currently the strongest overall evaluated variant for Recall@5, Precision@5, and MRR. Hybrid 1:1 produces the highest Hit@10, but loses Recall and Precision. Ratios from 2:1 through 4:1 largely approach Vector-only without surpassing it.

This experiment is evaluation-only. The production `HybridEvidenceRetriever` and its RRF behavior remain unchanged. There is currently no empirical reason to introduce a weighted-RRF variant in production; the final production retriever decision is deferred until Matching Evaluation measures the downstream effects.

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
    └── api
        └── FastAPI / Uvicorn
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

The Compose stack contains three responsibilities:

```text
postgres
→ persistent PostgreSQL + pgvector service

migrate
→ one-shot Alembic migration job

api
→ long-running FastAPI service
```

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

The current Requirement Parser evaluation uses:

- 21 job advertisements,
- independently frozen Requirement Ground Truth V2,
- atomic TP/FP/FN alignment,
- source-level coverage metrics,
- category and obligation accuracy,
- hallucination tracking,
- parse-success tracking.

The completed Retrieval Evaluation V2 additionally uses:

- 50 manually labeled retrieval cases, including 41 positive cases,
- Recall, Precision, Hit Rate, and Missed Evidence Rate at k=5 and k=10,
- MRR,
- positive-only aggregation,
- category-level diagnostics,
- ranking-vs.-representation miss analysis,
- evaluation-only weighted-RRF comparisons.

Evaluation data is treated as a development benchmark after prompt and architecture tuning. A fresh unseen holdout set should be created before making a final generalization claim about parser quality.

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
- current production default `HybridEvidenceRetriever` retained pending Matching Evaluation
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
- Phase-17 Retrieval Ground Truth V2 with 50 manually labeled cases
- Recall, Precision, MRR, Hit Rate, and Missed Evidence Rate at k=5 and k=10
- positive-only retrieval aggregation and category analysis
- ranking-vs.-representation miss analysis
- evaluation-only Weighted-RRF experiment for 1:1, 2:1, 3:1, and 4:1
- completed Phase 17.2 Retrieval Evaluation

Phase 17 is currently in progress. Requirement Extraction and Retrieval Evaluation are complete. Phase 17.3 Matching Evaluation is next, followed by full-system/recommendation evaluation and the remaining system metrics.

---

## Roadmap

The next engineering stages focus increasingly on production and platform tooling.

### Phase 15 — Docker

Completed:

- application Dockerfile based on Python 3.12 slim
- non-root runtime user
- `.dockerignore`
- environment-based container configuration
- PostgreSQL 16 + pgvector service
- Docker Compose networking
- persistent PostgreSQL named volume
- read-only candidate-profile bind mount
- PostgreSQL and API health checks
- dedicated one-shot Alembic migration service
- containerized API-to-database communication through `postgres:5432`
- API-to-host Ollama communication through `host.docker.internal`
- end-to-end container smoke test and persistence verification
- multi-stage build evaluated and intentionally deferred

### Phase 16 — CI

Completed:

- GitHub Actions workflow for push, pull request, and manual execution
- Python 3.12 runner setup
- pip dependency caching via `actions/setup-python` with `pyproject.toml` as cache dependency path
- Ruff format check and lint
- mypy type checking
- pytest execution
- PostgreSQL 16 + pgvector service container for integration tests
- explicit `TEST_DATABASE_URL` for CI database tests
- Docker image build validation in a separate job
- minimal repository permissions (`contents: read`)
- CI-specific test isolation fixes for API dependencies and private profile data

CD remains intentionally separate and is planned for the later release phase.

### Phase 17 — Evaluation

In progress.

Completed:

- 21-case job-advertisement evaluation dataset
- independently frozen Requirement Ground Truth V2
- Requirement Parser atomic alignment and source coverage evaluation
- one-shot baseline
- two-stage batched parser architecture
- Stage-1 source-recall optimization
- Stage-2 atomization comparison
- final 21-case Requirement Extraction baseline
- Retrieval Ground Truth V2 with 50 manually labeled cases
- Retrieval Evaluation V2
- Recall, Precision, and Hit Rate at k=5 and k=10
- Missed Evidence Rate
- positive-only aggregation and category analysis
- ranking-vs.-representation miss analysis
- evaluation-only Weighted-RRF experiment for 1:1, 2:1, 3:1, and 4:1

Current final Requirement Extraction baseline:

```text
Precision: 0.703
Recall:    0.716
F1:        0.709
Source Recall: 0.985
Parse Success: 21 / 21
```

Next in Phase 17.3:

- Matching Status Accuracy
- Unsupported Match Rate

Still to complete afterward:

- Recommendation Accuracy
- Hard-Blocker Detection
- Unsupported Claim Rate
- Schema Validation Rate
- runtime and model calls per analysis

### Phase 18 — Observability

Planned:

- structured logging
- metrics
- latency measurement
- error-rate monitoring
- model-call monitoring

### Phase 19 — Tool Interfaces

Planned application tools such as:

- analyze job
- compare jobs
- explain match
- identify profile gaps
- summarize evidence

### Phase 20 — Agent Workflow

Planned controlled agent orchestration with:

- explicit state
- bounded execution
- tool-based actions
- stopping conditions
- deterministic workflow transitions

### Later Infrastructure

Additional learning stages include:

- Kubernetes
- Terraform
- deployment architecture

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

### Retrieval and Downstream Evaluation

- The historical Phase-14 benchmark contains 20 manually labeled requirements, was substantially easier, and is not directly comparable with Retrieval Evaluation V2.
- Retrieval V2 contains 50 cases across broader requirement categories, including 41 positive cases.
- Vector top-5 Recall remains limited at 0.474. At top 10 it improves substantially to Recall 0.742 and Hit Rate 0.927, indicating that many remaining failures are ranking problems.
- Three positive Vector cases still contain no relevant evidence at top 10 and remain candidate/representation problems.
- Abstract DOMAIN_KNOWLEDGE, RESPONSIBILITY, and SOFT_SKILL requirements remain more difficult than concrete technologies, languages, or degrees.
- Weighted RRF does not currently provide an unambiguous overall quality improvement.
- The production default remains `HybridEvidenceRetriever`. No switch has been made because the downstream effect must first be measured through Matching Evaluation.
- Cross-lingual influence has not yet been evaluated through an isolated A/B test.
- The 50 cases remain a relatively small diagnostic development dataset. Generalization should later be checked against unseen holdout data.
- Matching quality has not yet been objectively measured at the same system-evaluation level. Status Accuracy and Unsupported Match Rate remain open Phase-17 metrics.
- Recommendation accuracy, hard-blocker detection, unsupported-claim rate, schema-validation rate, runtime, and model-call counts remain open.

The project deliberately freezes the current parser before continuing downstream evaluation. Further parser tuning should only be justified by system-level evidence rather than by optimizing individual benchmark cases.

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

The production Hybrid retriever was originally selected after the Phase-14 comparison. Phase-17 Retrieval V2 now favors Vector-only overall, but a production change is deliberately deferred until downstream Matching Evaluation is available.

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

Retrieval top-k:
5

ANN index:
None

Similarity threshold:
None

Automatic evidence indexing:
Disabled
```

Phase-17 evaluation finding:

```text
Vector-only currently provides the strongest overall retrieval quality on
Retrieval Ground Truth V2, especially at candidate depth 10.

No production switch has been made. The decision is deferred until
Matching Evaluation.
```

---

## Development Status

This project is actively under development.

The current implementation establishes the core AI application, retrieval/persistence architecture, a reproducible Docker Compose runtime, automated GitHub Actions CI, and the first two completed blocks of Phase-17 system evaluation. Requirement Parser V2 is frozen, Phase 17.1 Requirement Extraction Evaluation is complete, and Phase 17.2 Retrieval Evaluation is complete. The next step is Phase 17.3 Matching Evaluation, followed by full-system evaluation. Observability follows only after those evaluation blocks.
