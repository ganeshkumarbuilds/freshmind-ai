# Phase 13 final engineering report

**Completion verdict: COMPLETE.** The verified local PostgreSQL serving publication, production-oriented API, authenticated planner workflow, managed migrations, Neon development connectivity and authenticated smoke test, and required aggregate coverage gates passed. The remote development schema is migrated and authentication has been exercised. The complete 100,000-row serving publication resides in the isolated local PostgreSQL database; a remote serving publication can be performed using the same publication command when needed.

Starting revision `725ec6c` on `main` with a clean working tree. The Phase 9–12 verified artifacts were reused. The training cutoff remains May 29, 2024; the historical and calibration cutoff remains June 5; June 6 predictions are unlabeled. No model was trained during this phase. Reserved outcomes and the sealed evaluation split were untouched.

## Implementation and database

FastAPI runs through `backend.app.main:app` and uses SQLAlchemy sessions, Psycopg, Alembic, strict Pydantic inputs, Argon2id password hashes, signed expiring JWTs and database-backed session revocation. The schema contains 13 application tables, including users, authentication sessions, stores, categories, products, series, publications, model versions, forecasts, recommendation summaries, explanation summaries, saved scenarios and audit events. A transaction-scoped advisory lock and active-publication uniqueness constraint protect publication switching. Forecast IDs are stable within a publication. The serving publication reconciles source membership and forecast/recommendation parity in bounded batches before activation.

| Verified local record | Count |
| --- | ---: |
| Stores | 898 |
| Categories | 356 |
| Products | 865 |
| Store–product series | 50,000 |
| Active publications | 1 |
| Model versions | 2 |
| Ridge A forecasts | 50,000 |
| DL-B forecasts | 50,000 |
| Recommendation summaries | 100,000 |
| Explanation summaries | 100,000 |

Publication fingerprint `b48aba66b59a74c609dfb12f091ae5852400ae8fb19d8a5aefa821ac12aaed12`. Initial local publication took 51.672 seconds with peak process-tree RSS 407,957,504 bytes. The isolated native PostgreSQL 18 cluster listens on port 55432; the existing service was preserved. Initial upgrade, repeat upgrade and Alembic ORM consistency check passed. Idempotence, duplicate/FK rejection, complete replacement inside a rolled-back transaction and preservation of the original active publication were exercised against that disposable cluster.

## Neon integration

The configured root `.env` held a JDBC-formatted Neon URL with query credentials. The application now normalizes that format into a Psycopg URL without printing or rewriting the original configuration. Both runtime and Alembic read the single `DATABASE_URL`. A read-only connection returned `SELECT 1` successfully and Psycopg confirmed client TLS. The PostgreSQL catalog initially contained zero public tables. The initial managed upgrade, repeat upgrade and `alembic check` passed against the configured development database. Public statistics, temporary-user registration, login, authenticated identity, logout and revoked-token rejection passed through the application using Neon. The temporary user and associated audit records were removed. No destructive migration was performed. Full forecast-serving verification was conducted on the local complete publication. See [database integration](../docs/database-integration.md).

## API and parity

The [API guide](../docs/backend-api.md) lists all 30 application routes plus health endpoints, authentication and reproducible examples. The real Uvicorn workflow passed every requested planner step, including authenticated dashboard, catalog, forecast selection, calibrated uncertainty, embedded default recommendation, modified inventory calculation, Ridge/DL-B comparison, detailed Ridge and neural attributions, scenario persistence and updates, ownership isolation, deletion, logout and revoked-token rejection. The request validation tests cover oversized bodies, invalid dates, negative inventory, invalid/expired credentials and requested privilege escalation. OpenAPI and Swagger responded successfully.

Publication compares all 100,000 source records on forecast keys, target date, model, prediction, recommendation, expected cost and model/calibration versions. The API integration checks prediction and modified recommendation parity at an absolute tolerance of 1e-12 against verified Parquet/direct planner results, and tests the published 90% interval. Detailed Ridge retrieval returned 18 features. The precomputed and uncached DL-B paths both returned 28 contributions. The original cached neural failure was resolved by applying the heavy-operation RAM preflight only to uncached neural computation. A focused regression forces the heavy gate to fail and verifies cached detail remains usable while uncached detail is rejected. The explicit analytical integration test independently reproduced the explanation artifacts and exercised version rejection and planner parity.

User registration enforces email uniqueness and planner role, passwords are hashed using Argon2id, and tokens validate signature, issuer, audience, expiry and database session. Session revocation, unauthorized access, cross-user scenario read/update/delete rejection, request-body and pagination limits, restricted CORS and safe structured error handling were exercised. SQL parameters remain bound and hidden in database diagnostics. Local temporary accounts left by failed earlier testing were cleaned up. The normal-server verification uses generated disposable credentials.

## Performance and resources

The final real-server run used `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`. Startup to readiness was 4.184 seconds, idle server subtree RSS was 310,226,944 bytes, total workflow elapsed time was 10.999 seconds, and sampled peak verification process-tree RSS was 1,070,530,560 bytes. The measured peak includes the client and server during detailed attribution and concurrent requests. The 2,500,000,000-byte ceiling and heavy-operation available-RAM preflight were preserved. The server was stopped after the smoke workflow.

| Local HTTP measurement | Observed milliseconds |
| --- | ---: |
| Public statistics | 2.0 |
| Authenticated dashboard overview | 173.5 |
| Authentication requests | 40.9–46.2 |
| Store browse / product search | 14.5 / 12.0 |
| Forecast query | 5.1–13.6 |
| Inventory recommendation | 10.7 |
| Inventory comparison | 10.4 |
| First explanation summary (cold imports) | 3,647.2 |
| Ridge detail | 535.0 |
| Precomputed neural detail, cold / warm | 343.6 / 9.7 |
| Uncached neural detail | 458.7 |
| Six forecast requests, three workers | 96.8 total |

Concurrent individual requests took 9.9–82.7 ms with six successful responses. These are measured local observations. The Neon smoke was deliberately small: registration 8.603 seconds, login 2.854 seconds and logout 3.998 seconds, including remote database round trips. No cloud stress test was performed.

## Quality gates

The complete offline run passed 309 tests (305 analytical and four backend) with 14 real-data tests deselected, in 343.10 seconds. The additional cached-neural regression passed, alongside the updated JDBC configuration test; the complete workflow passed again after adding bounded concurrency. This establishes 310 distinct passing offline tests. The explicit Phase 12 real-data explanation integration passed in 50.67 seconds. Coverage below combines the offline run, authorized real-data test and focused backend regressions, with no production exclusions.

| Gate | Required | Measured | Result |
| --- | ---: | ---: | --- |
| Overall statement | 93% | 95.23% | Pass |
| Overall branch | 80% | 85.54% | Pass |
| Overall combined | 90% | 93.03% | Pass |
| Backend combined | 90% | 91.52% | Pass |
| Forecasting package combined | 90% | 90.73% | Pass |
| Reconstruction package combined | 90% | 93.88% | Pass |
| Deep learning package combined | 90% | 96.63% | Pass |
| Optimization package combined | 90% | 94.64% | Pass |
| Explainability package combined | 90% | 96.83% | Pass |

Ruff lint and format checks passed, as did `git diff --check` and `pip check`. The installed Starlette TestClient emits an upstream AnyIO deprecation warning; it did not affect test results. Some individual backend modules have lower coverage than the aggregate gate, and the established data package combined coverage is 86.04%. No coverage was excluded to increase the measured percentages.

## Dependencies, reproduction and future integration

Installed backend versions are FastAPI 0.115.12, Uvicorn 0.34.2, SQLAlchemy 2.0.41, Alembic 1.16.1, Psycopg and Psycopg-binary 3.2.9, Pydantic 2.11.5, Pydantic-settings 2.9.1, Argon2-cffi 25.1.0, PyJWT 2.10.1, HTTPX 0.28.1 and email-validator 2.2.0. Backend extras are declared in `pyproject.toml`. The existing analytical dependencies are preserved. Local development URL is `http://127.0.0.1:8000`, Swagger is `/docs`, and OpenAPI is `/openapi.json`. Reproduction commands are in the [API guide](../docs/backend-api.md) and [database guide](../docs/database-integration.md). For browser authentication use short-lived bearer tokens held in memory and HTTPS for production. See [FastAPI security guidance](https://fastapi.tiangolo.com/tutorial/security/oauth2-jwt/).

The future React application can consume the typed API, with model, calibration and publication fingerprints carried through each planner workflow. Future RAG retrieval should call authenticated bounded service routes, retain source provenance and apply the same user-ownership checks. Vector extension provisioning and UI implementation are deferred.

## Repository state

Modified `.env.example`, `pyproject.toml`, `README.md`, `docs/development-roadmap.md`, `docs/system-architecture.md`, and `docs/database-design.md`. Created the backend application, migration files, Docker Compose development configuration, backend tests, `scripts/publish_backend.py`, `scripts/verify_backend.py`, `docs/backend-api.md`, `docs/database-integration.md` and this report. Local disposable database data, actual credentials and measurement files stay in ignored locations. No existing scientific artifacts were overwritten. The working tree contains the Phase 13 changes on `main` at `725ec6c`. No commit, push, deployment or Phase 14 work was performed.

Recommended commit message: `feat: integrate verified forecasts with authenticated FastAPI and PostgreSQL backend`.
