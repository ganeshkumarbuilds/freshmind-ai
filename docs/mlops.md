# MLOps workflows

The release verification workflow uses existing immutable, checksummed manifests and the Phase 13 published database registry. `python -m scripts.verify_release` verifies the pinned processed dataset provenance through `Artifacts`, the actual Ridge A and DL-B model bundles, calibration and reconstruction identities, current publication, model metadata and exactly 50,000 forecasts per model with matching recommendation and explanation counts. A verified compatible active-publication switch can be requested with `--activate-compatible`; it acquires the existing publication advisory lock. First place and verify the intended immutable bundle and its matching database publication. Incompatible or incomplete releases are rejected. Retain previous artifacts and manifests for rollback. The knowledge publication has its own transactional active pointer and version.

`python -m scripts.monitor_models` runs bounded chronological historical distribution checks on May 1–7 and May 23–29, and compares unlabeled May 30/June 6 DL-B forecasts and unflagged development proxy residuals. PSI uses reference quantiles, explicit constant-input bins and a small floor for zero-frequency bins. PSI below 0.10 is stable, 0.10–0.25 warrants watching and at least 0.25 indicates investigation. Missingness, support and means are recorded. Distribution shifts alone cannot establish performance decline. No post-June 5 observed outcomes are accessed.

The API uses bounded-cardinality aggregate request counters, status categories, aggregate authentication failures, total latency, Copilot retrieval and provider error counters. The authenticated `/api/v1/copilot/operations` endpoint reports process-local operational counters, database readiness and active artifact identity. The health endpoints remain available for process and publication readiness. These are development observations, with no production monitoring history.

## Container development

`backend/Dockerfile`, `frontend/Dockerfile` and `compose.phase15.yaml` define separate CPU-only API and React/nginx images and a pgvector-enabled PostgreSQL 18 database. A new named volume and loopback host port 55433 preserve the previous database. Create an ignored `.env.compose` with a strong `POSTGRES_PASSWORD`, a corresponding `DATABASE_URL=postgresql+psycopg://freshmind:<encoded-password>@db:5432/freshmind`, a random `JWT_SECRET_KEY` and optional free-provider settings. These values are injected at runtime. Use the single local `DATABASE_URL` for both app and migrations inside the container. Do not use the root Neon URL for this development database.

From the project root:

```powershell
docker compose --env-file .env.compose -f compose.phase15.yaml up -d db
docker compose --env-file .env.compose -f compose.phase15.yaml build
docker compose --env-file .env.compose -f compose.phase15.yaml run --rm backend python -m alembic -c backend/alembic.ini upgrade head
docker compose --env-file .env.compose -f compose.phase15.yaml run --rm backend python -m scripts.publish_backend
docker compose --env-file .env.compose -f compose.phase15.yaml run --rm backend python -m scripts.index_knowledge
docker compose --env-file .env.compose -f compose.phase15.yaml up -d backend frontend
```

The existing `data/processed` artifact tree is mounted rather than copied into the image. Application serving and indexing reuse verified artifacts without retraining. The development Compose database requires explicit publication. The `docker compose config` structure was validated; Docker Engine is unavailable on the current Windows host, so actual image builds and container smoke tests remain pending.

## CI

`.github/workflows/ci.yml` defines CPU Python checks, migrations and disposable pgvector service fixture tests, frontend type/lint/unit/build checks and container image builds. The workflow uses synthetic credentials and excludes real-data tests from normal CI. It neither downloads the full dataset nor trains models. The optional PostgreSQL fixture transaction tests exact vector retrieval and rollback on a dedicated service. Remote GitHub Actions execution remains unverified until a workflow runs. Use local Ruff, Pytest, npm and Compose configuration validation for the corresponding checks.
