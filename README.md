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
                    Requirement Extraction
                       Local LLM / Ollama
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

Job advertisements are converted into structured `JobRequirement` objects using a local LLM.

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

Current generation model:

```text
qwen3.5:4b
```

The LLM integration is hidden behind provider interfaces so that the application layer is not directly coupled to Ollama.

The provider implementation includes:

- structured output validation
- configurable timeouts
- retries
- controlled error handling
- deterministic model settings where appropriate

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

The retrieval strategies were compared using:

```text
20 manually labeled JobRequirements
```

Ground-truth evidence was defined independently from the retrieval results.

The evaluation uses:

- Recall@5
- Precision@5
- Mean Reciprocal Rank
- Hit Rate@5

Results:

| Retriever | Recall@5 | Precision@5 | MRR | Hit@5 |
| --- | ---: | ---: | ---: | ---: |
| Keyword | 0.762 | 0.453 | 0.800 | 0.850 |
| Vector | 0.858 | 0.330 | 0.975 | 1.000 |
| Hybrid | **0.925** | 0.360 | 0.908 | **1.000** |

Hybrid retrieval was selected as the production default because candidate generation prioritizes recall.

Relevant evidence that is missed during retrieval cannot be recovered by downstream matching, while additional irrelevant candidates can still be rejected later by the evidence-matching and validation layers.

This is a system-specific decision based on the current evaluation dataset. It is not intended as a general claim that hybrid retrieval is always superior.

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
- qwen3.5:4b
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

### Quality

- pytest
- mypy
- Ruff
- integration tests
- real PostgreSQL tests
- retrieval evaluation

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

The project has completed development through:

```text
Phase 14
```

---

## Roadmap

The next engineering stages focus increasingly on production and platform tooling.

### Phase 15 — Docker

Planned:

- application Dockerfile
- PostgreSQL container
- Docker Compose
- container networking
- health checks
- persistent volumes

### Phase 16 — CI/CD

Planned:

- GitHub Actions
- automated linting
- type checking
- automated tests
- build validation

### Phase 17 — Evaluation

Planned system-level evaluation including:

- requirement extraction quality
- matching accuracy
- retrieval metrics
- recommendation accuracy
- hard-blocker detection
- larger job-advertisement test set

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
Generation model:
qwen3.5:4b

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

---

## Development Status

This project is actively under development.

The current implementation establishes the core AI application and persistence architecture. Upcoming phases focus on containerization, CI/CD, evaluation, observability, agent workflows, and infrastructure engineering.
