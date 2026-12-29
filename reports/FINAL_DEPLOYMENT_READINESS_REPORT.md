# FreshMind AI - Final Deployment Readiness Report

## Baseline Audit - 28 December 2026

This section records the read-only condition before any staging database startup, migration, seed, application change, or deployment action in this task. It preserves prior user work. The existing `reports/END_TO_END_AUDIT_REPORT.md` remains the historical audit record.

### Repository and working tree

- Project: `C:\Projects\AIML\freshmind-ai`.
- Branch and HEAD: `main`, `72ae56c8e8b98df347845ae277e34b66cbc6a02e`.
- Existing modified file: `reports/END_TO_END_AUDIT_REPORT.md`.
- Existing untracked user files preserved: `freshmind-runtime-artifacts.zip`, `frontend/vercel.json`, and `reports/staging-artifact-manifest-20261223.csv`.
- No source, deployment, database, or generated artifact files were modified during this baseline.

### Database safety and staging status

- The only staging configuration inspected was `data/processed/backend-local/.env.test`. Values were not printed.
- Secret-safe parsing verified that its configured host is exactly `127.0.0.1`, its port is exactly `55432`, and its database and username identity fields are present.
- No database on port `5432` was contacted. Neon was not contacted.
- The separate PostgreSQL 18 cluster directory `data/postgres-staging` exists. Its PID file is stale: the recorded process is absent. There is no listener on port `55432`.
- A read-only SQLAlchemy connection attempt, after validating the staging config, failed with an operational connection error. No SQL was executed.
- `server_encoding`, `client_encoding`, Alembic revision, schema/table state, and row counts are **UNKNOWN** because the staging server is stopped. No migration or data query has run.
- Eight of the 17 configured Copilot corpus documents contain at least one character not representable in Windows-1252. If this cluster is WIN1252, embedding-enabled publication cannot safely store the complete corpus. Server encoding must be verified before retrying publication; `PYTHONUTF8` alone is not an acceptable substitute.

### Existing project verification carried into this baseline

The most recent fresh verification recorded before this baseline found: frontend typecheck, ESLint, and 21 frontend unit tests passing; 22 backend offline tests passing; Ruff lint/format and `pip check` passing; a production Vite build and local preview passing in an external temporary output directory. OpenAPI registered 38 API operations. Liveness and public statistics returned 200 in an in-process app smoke test; readiness returned 503 with no database configured.

The complete offline Python/ML run had 325 passed, 21 deselected, and two resource-preflight failures when available memory fell below the fixed 2.5 GB threshold. Both failed tests passed when rerun alone after available RAM recovered. Safeguards were unchanged.

PostgreSQL integration and Playwright remain unverified. The E2E suite writes test records and must only target the isolated staging database. The prior task's reported 6 failures and 23 passes are historical user-provided results, not fresh evidence from this baseline.

### Artifacts and deployment configuration

- The staging artifact manifest exists at `reports/staging-artifact-manifest-20261223.csv`; the previous audit verified all 76 included files, their recorded byte sizes and SHA-256 checksums, with no missing files or checksum mismatches.
- The pinned sentence-transformers cache exists under `data/processed/backend-local/hf-cache`; runtime model loading is configured for local-only cache use by default.
- `frontend/vercel.json` exists from the prior audit and contains the SPA rewrite.
- No Render service configuration file was found. The deployment still needs a Render web-service start command using `0.0.0.0` and `$PORT`, artifact disk mapping, and staging environment settings. No hosting configuration was changed in this baseline.

## Execution Log

Further findings, approved-safe actions, test evidence, and remaining release gates will be appended below without replacing this baseline.


## Staging Verification and Implementation Results — 28 December 2026

### Database and application verification

- Started only the existing PostgreSQL 18 cluster under `data/postgres-staging`, whose validated configuration is loopback-only on port `55432`. No connection was made to port `5432`, Neon, or any hosted database.
- Read-only verification found the configured staging database at Alembic revision `0002`, with PostgreSQL server and client encoding `WIN1252`. The cluster does not have the `vector` extension installed, and PostgreSQL reports it unavailable.
- The configured staging role does not have `CREATEDB`. The current database was not dropped, reset, truncated, or schema-reset.
- Reproduced a concrete failure by binding a Unicode box-drawing character (present in the local Copilot corpus) through SQLAlchemy: CP1252 encoding raises `UnicodeEncodeError`. This is why full knowledge-corpus publication cannot safely proceed against the existing staging database.
- An administrator-created, separate `freshmind_staging_utf8` database using `template0` and the staging role as owner is pending. No migration, index, seed or corpus write has been run against it.
- With the existing isolated database, four selected PostgreSQL tests passed in 632.39 seconds:
  `pytest -p no:cacheprovider -m postgres backend/tests/test_backend.py::test_publication_and_constraints backend/tests/test_backend.py::test_new_publication_rollback backend/tests/test_backend.py::test_cached_neural_detail_does_not_require_model_preflight backend/tests/test_copilot_database.py::test_transactional_fixture_retrieval -q`
  Tests that delete fixture records were intentionally excluded to preserve all existing staging data. After the run, read-only counts for the existing publication, forecasts, recommendation summaries, stores, products, series, users, and knowledge tables were unchanged.
- A FastAPI app built with the validated staging settings started successfully; `GET /health/ready` returned HTTP 200. OpenAPI exposes 38 operations. This verifies startup and readiness for the existing database, not the end-to-end correctness of all 38 operations.

### Verified defect fixed

- Found that CI configured its PostgreSQL service and `FRESHMIND_TEST_DATABASE_URL` for port 5432, while the database test fixtures ignored that variable and read the local ignored `.env.test` pinned to 55432. This meant CI’s database tests could silently skip or target a different endpoint than its declared service.
- Added a shared test-only resolver that prioritizes `FRESHMIND_TEST_DATABASE_URL`, validates the exact loopback host and port `55432`, and checks identity consistency with the ignored local configuration when both exist. Updated database fixtures and CI’s mapped service port to `55432:5432`. This does not alter application or production database configuration.
- Added a focused RED/GREEN regression test for rejecting non-loopback or non-55432 targets.
- Verification after the change: backend offline tests `23 passed, 7 deselected` in 13.40 seconds; the focused database-target test `1 passed`; targeted Ruff lint and format checks passed; YAML parsed successfully and confirmed CI maps host port 55432; `git diff --check` passed. One upstream Starlette/AnyIO deprecation warning remains.

### Other fresh verification

- Frontend unit tests: `npm.cmd test -- --configLoader runner` — 21 passed across 4 files in 5.98 seconds. The default Vitest invocation remains blocked by Windows EPERM when Vite tries to write a temporary config under `frontend/node_modules/.vite-temp`; the runner loader avoids that path and is deprecated by Vite for a future major release.
- Frontend production build: `npm.cmd run build -- --configLoader runner --outDir C:\Projects\AIML\freshmind-build-audit-20261228-03` — passed; TypeScript check passed as part of the command; 2,887 modules transformed. The generated `index.html` JavaScript and CSS asset references both resolved to existing files. The pre-existing `frontend/dist` directory was preserved.
- ML/offline suite: 325 passed, 21 deselected, and 2 tests failed their unchanged 2.5 GB available-memory preflight when available memory measured 2,441,814,016 and 2,363,539,456 bytes. Both tests passed when rerun alone after available RAM recovered. No resource safeguard was lowered.
- Local-only sentence-transformer cache smoke test passed using the pinned cache: output shape `(1, 384)`, dtype `float32`; no download or external provider call was made.
- Earlier fresh results carried forward from this task: Python offline tests initially 22 passed; Ruff and `pip check` passed; the Vite build and preview succeeded in an external temporary directory. The post-fix backend count above is separate and should not be added to the earlier count as a distinct suite total.

### Deployment findings and release gates

- The runtime artifact manifest records the previously verified artifact bundle (76 files, with existing sizes and SHA-256 checksums and no missing files). The pinned embedding cache is present locally. The runtime artifacts must be staged on persistent storage before the Render FastAPI process starts; build and pre-deploy phases cannot be assumed to see a mounted disk.
- Vercel can serve the frontend with the repository’s existing SPA rewrite. The frontend must receive the staging backend origin at build time, and backend CORS must explicitly allow the deployed staging frontend origin.
- Release gates still open:
  1. Admin must create and confirm the isolated UTF-8 staging database; then migrate and verify schema only in that database.
  2. Publish/index the full local knowledge corpus in UTF-8 staging and verify citation retrieval/tool workflows.
  3. Run the remaining non-destructive database integration tests against the confirmed UTF-8 staging target. Keep deletion/reset-oriented tests excluded unless their fixtures are changed to use isolated, transaction-rollback-only records.
  4. Run safe browser E2E against staging after confirming its data-isolation behavior; current Playwright is not run because it can delete records and the corpus is not indexed.
  5. Complete production-like startup/build and environment checks for the actual staging hosting configuration. Do not use production Neon for any of these tests.
- Dependency advisory scanning, secret scanning, and GitHub Actions-specific validation remain incomplete where tools or upstream advisory access are unavailable; `pip check` and local YAML parsing are not substitutes for those scans.

### Modified files and worktree

Files changed for the verified test-configuration fix: `.github/workflows/ci.yml`, `backend/tests/conftest.py`, `backend/tests/test_backend.py`, `backend/tests/test_copilot.py`, and `backend/tests/test_copilot_database.py`. Previously existing user changes, including `reports/END_TO_END_AUDIT_REPORT.md`, `frontend/vercel.json`, `freshmind-runtime-artifacts.zip`, and `reports/staging-artifact-manifest-20261223.csv`, remain preserved. This report is newly created and is being appended to.

## Final Deployment Verdict

**NOT READY FOR DEPLOYMENT.** The Unicode database encoding defect blocks complete Copilot knowledge publication, and remaining integration and browser E2E acceptance evidence is not complete. Deployment can be reconsidered after the isolated UTF-8 database is confirmed, migrations and all required safe integration tests pass, the complete corpus is indexed and retrieval verified, the browser workflow is validated without touching existing records, and the hosting environment/build settings are checked. No deployment, commit, or push has occurred.



## UTF-8 Staging Continuation - 28 December 2026

This section supersedes the earlier pending-database and pre-index status above. It records results after the administrator confirmed the isolated UTF-8 database.

### Isolated test configuration and schema

- Created `data/processed/backend-local/.env.test.utf8` separately from the existing `.env.test`. Git confirms the new file is ignored. The existing `.env.test` and `.env.env.test.backup-20261228` remain present and untouched. The root `.env` and production configuration were not changed. No credential value is recorded here.
- Validated the new connection identity as database `freshmind_staging_utf8`, host `127.0.0.1`, port `55432`, owner `freshmind`. SQL verified both server and client encodings are UTF8. Port 5432 and Neon were not used.
- Applied the existing Alembic upgrades to this new database only. Current revision is `0002`; `alembic check` reports `No new upgrade operations detected.` The schema has 19 public base tables. The migration does not install pgvector because this local PostgreSQL installation reports that extension unavailable. The tested supported fallback is hybrid local exact retrieval using stored float arrays.
- The previous staging database was not migrated, reset, dropped, truncated, or modified by this continuation.

### Artifact publication and Copilot knowledge

- Artifact lineage verification passed using the existing project artifacts and manifests. Publication to the previously empty UTF-8 database succeeded with 100,000 forecast rows, 100,000 recommendation summaries, 100,000 explanation summaries, 898 stores, 865 products, and 50,000 series. One active forecast publication was verified afterward. The publication preflight observed 4,960,546,816 bytes of available system RAM.
- Inspected the pinned sentence-transformer cache before indexing. It contains 15 files totaling 91,578,367 bytes, including the pinned model weights. Published all 17 approved corpus documents using the cache with Hugging Face and Transformers offline mode enabled and model downloads disabled. Result: 189 chunks and 189 computed embeddings in 32.64 seconds. One active knowledge publication was verified. No live provider request was made.
- The safe PostgreSQL integration selection passed: 5 passed in 71.66 seconds, including artifact publication/reuse, rollback, cached explanation, real knowledge/release retrieval, and the transactional retrieval fixture. The local embedding retrieval test accepts the verified local-exact mode. Tests containing fixture cleanup DELETE statements were excluded.

### Full offline regression and frontend checks

- Full non-real-data, non-PostgreSQL suite: `pytest -p no:cacheprovider -m "not real_data and not postgres" --tb=short` — 329 passed, 21 deselected, 1 upstream Starlette/AnyIO deprecation warning, in 165.67 seconds. The run started with 5,061,971,968 bytes of available RAM and preserved the 2.5 GB preflight.
- Frontend typecheck passed. ESLint passed. Frontend unit tests passed: 21 tests across 4 files.
- Production build passed to `C:\Projects\AIML\freshmind-build-audit-20261228-04`; TypeScript passed in the build command and 2,887 modules transformed. The generated HTML JavaScript and CSS references resolved to existing output files. `frontend/dist` remains intact.
- Targeted Ruff lint and format checks passed for the changed Python test files; the focused configuration regression tests passed, 2/2. `pip check` passed with no broken requirements. `git diff --check` passed before this report append.
- A prior full ML run had two resource-preflight failures when available RAM fell below the configured threshold; the fresh full offline run above passed all selected tests without lowering safeguards.

### API and E2E verification

- A FastAPI `TestClient` smoke against the UTF-8 staging database passed 32 operations: liveness/readiness, public stats, registration/login/authenticated identity, catalog and forecast reads, dashboard and historical demand reads, computational inventory recommendation/compare/sensitivity, explanations, model importance, scenario listing, and Copilot status/operations/conversation-list/evidence endpoints.
- This smoke created one randomly named staging audit user and one login session, which were retained in the dedicated staging database. No records were deleted. Resulting database counts include one user and one auth session.
- These results do not establish that all 38 registered OpenAPI operations passed, do not exercise Uvicorn over a network socket, and do not exercise an external OpenRouter generation request. Direct knowledge retrieval and offline Copilot tests passed; live provider-backed question generation remains unverified in this continuation.
- Playwright was inspected but not run. Both existing E2E specs create accounts and exercise explicit DELETE operations for a saved scenario or conversation. With the instruction not to execute destructive database operations, those specs were not launched. A safe future E2E route is to add a mocked-API browser suite for UI-only flows or obtain explicit scope to use a disposable database and allow deletion of only uniquely test-created records. Current E2E status remains **BLOCKED / NOT RUN**.

### Current release verdict

**NOT READY FOR DEPLOYMENT.** The isolated UTF-8 database, schema, artifact publication, embedded knowledge publication, safe integration selection, offline regressions, and frontend checks now pass. Remaining release evidence includes safe browser E2E, production-like Uvicorn/network verification, live provider-backed Copilot acceptance where configured, and the unavailable or incomplete dependency advisory, secret scanning, and GitHub Actions validation checks. Do not interpret the 32-operation API smoke as complete API coverage.

No Neon access, production database changes, commits, pushes, or deployments occurred.



## Isolated E2E and HTTP Verification - 28 December 2026

### Destructive-operation review and isolation

- Inspected both Playwright specifications. `workflow.spec.ts` deletes the saved scenario it created through the UI after verifying edit and ownership behavior. `copilot.spec.ts` deletes the conversation it created through the UI after verifying retrieval, tools, citations, persistence, and ownership. Neither specification runs a global cleanup or deletes pre-existing records. Both create uniquely named users; those accounts are retained during the test run.
- The PostgreSQL role had no CREATEDB privilege. An administrator created the separate `freshmind_e2e` database. Its separate ignored configuration is `data/processed/backend-local/.env.test.e2e`.
- Before migrations, the E2E database was independently verified as empty, owned by `freshmind`, on `127.0.0.1:55432`, with UTF8 server and client encodings. It was migrated to Alembic revision `0002` and seeded from the verified artifacts and offline embedding cache. The populated `freshmind_staging_utf8`, prior staging database, port 5432, and Neon were not used for browser tests.
- Existing Phase 14/15 screenshots and Playwright result files were present. Test screenshot and result output were redirected to unique external directories, preserving those existing files.
- The first browser run found a concrete test-configuration defect: the Playwright API request fixture inherited the frontend base URL, so direct API calls went to the Vite preview and returned 502/HTML instead of reaching FastAPI. Both specs now use the explicit `FRESHMIND_E2E_API_URL` for direct API requests. Existing assertions were retained, and a successful owner-scoped scenario-detail assertion was added.
- A subsequent repeated run hit the unchanged in-memory registration rate limit because the same Uvicorn process served prior attempts. Restarting the test server reset only its process-local limiter. No limiter setting was changed.
- Final Playwright command:
  `npm.cmd run e2e -- --output C:\Projects\AIML\freshmind-e2e-results-20261228-04 --reporter=list`
  with the frontend API URL, E2E database selector, and unique screenshot directory set in the process environment. Result: **2 passed** (Copilot retrieval/tools/persistence/mobile and planner/responsive workflow).
- After the failed setup attempts, the isolated E2E database contained 12 users with the test-only `phase14-`/`phase15-` email prefixes, one test-owned scenario, and one test-owned conversation. Because the E2E database had been confirmed empty before tests, cleanup was scoped to those test-created users and their sessions, audit events, scenarios, and conversations only. It deleted 12 users, 17 auth sessions, 35 audit events, one scenario, and one conversation (with its dependent turns). Final E2E counts are zero users, sessions, scenarios, conversations, and turns. The forecast and knowledge publications remain intact.

### Uvicorn and route verification

- Started FastAPI with Uvicorn on loopback port 8017 against `freshmind_staging_utf8`. Actual HTTP checks passed: liveness 200, readiness 200, public statistics 200, registration 201, login 200, authenticated identity 200, unauthenticated forecasts 401, authenticated forecasts 200, inventory recommendation 200, and Copilot status 200. Historical series count was 50,000. The test accounts and their sessions were retained; no rows were deleted from the populated database.
- Uvicorn on port 8017 made one configured `openrouter/free` generation attempt after the provider status endpoint indicated the free route was configured. The Copilot API returned its fallback response with `provider-error`; no provider-returned model identifier was available. The provider exception is intentionally sanitized, so its transport/provider cause was not exposed. No retry or paid-model call was made. Live generation therefore remains **unverified/failed**.
- The OpenAPI schema contains 38 operations under `/api/v1`, plus two health routes. The earlier 32-operation smoke figure counted calls rather than unique `/api/v1` operation IDs (it included health calls and queried both importance-model values). The additional safe Uvicorn and isolated Playwright runs exercised the remaining route methods, including logout, scenario create/get/update/delete, Copilot conversation create/detail/delete, and Copilot question submission. The positive owner scenario-detail case is asserted in the final E2E run. All 38 `/api/v1` operations now have a current successful or expected authorization-boundary HTTP exercise; this does not validate every parameter combination.
- Playwright was run with provider credentials explicitly disabled in the E2E server environment. Its Copilot retrieval and local tool workflow passed against the published local corpus without external generation.

### Current work and release verdict

Changed for this continuation: `backend/tests/conftest.py`, `backend/tests/test_backend.py`, `frontend/e2e/copilot.spec.ts`, and `frontend/e2e/workflow.spec.ts`. Existing modified files and untracked artifacts remain preserved. The E2E config is Git-ignored. No database configuration outside the two ignored local test configs was changed.

**NO-GO - NOT READY FOR DEPLOYMENT.** Local migrations, artifact publication, embedded knowledge retrieval, unit/regression checks, Uvicorn HTTP checks, and both isolated Playwright workflows pass. The free-provider generation attempt returned an error with no actual model identifier. Dependency advisory scanning, secret scanning, and GitHub Actions validation remain incomplete. A production-like hosting configuration and staging deployment have not been verified. Do not infer deployment readiness from API route coverage alone.

No commit, push, or deployment occurred.


## Final Security and Production Deployment Audit — 28 December 2026

This section records the final security and hosting review. It supplements the historical results above; it does not recast previous test executions as tests newly run in this audit. No database, Neon, production environment, hosting service, or deployment was accessed. No credentials were printed.

### Dependency security

- Installed Python package consistency check: `python -m pip check` **PASS**, no broken requirements. This is not a vulnerability scan.
- `pip-audit` is unavailable (`No module named pip_audit`). The network-restricted environment also rejected the attempt to retrieve PyJWT 2.15.1 from PyPI, so no Python advisory database scan could run.
- The project and environment pin PyJWT 2.10.1. Reviewed GitHub advisories report a JWK/JWKS algorithm allow-list bypass for PyJWT >=2.9.0 and <2.13.0, an empty HMAC key in the JWK path through 2.13.0, and DER public-key confusion below 2.14.0. The current application uses a static HS256 secret with an explicit algorithm list and does not use PyJWK/PyJWKClient, so the described JWK preconditions are not present in the inspected runtime path. The dependency pin is nevertheless behind these patched releases and is an unresolved dependency-security finding. A PyPI release page confirms PyJWT 2.15.1 supports Python 3.11. It was not adopted because package retrieval and verification were blocked; no untested dependency change was retained. References: [algorithm allow-list advisory](https://github.com/advisories/GHSA-jq35-7prp-9v3f), [empty JWK HMAC advisory](https://github.com/advisories/GHSA-pxh4-856f-4h89), [DER key advisory](https://github.com/advisories/GHSA-p4g4-x82p-q773), [PyJWT 2.15.1 metadata](https://pypi.org/project/PyJWT/2.15.1/).
- `npm audit --json` was attempted from `frontend`; npm could not reach `https://registry.npmjs.org/-/npm/v1/security/advisories/bulk`. No complete direct or transitive npm vulnerability report is available. `npm ls --all --depth=0` and targeted dependency resolution succeeded. Resolved React Router is 7.18.8 and Vite is 8.4.5. The reviewed React Router advisories are patched by 7.18.0 and concern SSR/framework modes; the project is a client-side SPA. The reviewed Vite 2026 advisories affect earlier Vite branches/ranges and/or particular custom middleware; the resolved 8.4.5 is outside the listed affected ranges. These targeted checks do not replace a current npm audit. References: [React Router SSR advisory](https://github.com/advisories/GHSA-337j-9hxr-rhxg), [React Router route-matching advisory](https://github.com/advisories/GHSA-chx6-hx7r-mcp5), [Vite custom middleware advisory](https://github.com/advisories/GHSA-9jrq-w75r-8gcw), [Vite exposed dev-server advisory](https://github.com/advisories/GHSA-p4f5-76q4-ffq7).
- No blind dependency upgrades were made. **Python and Node vulnerability scans remain incomplete.**

### Secret scanning and ignore rules

- A local pattern-based check scanned current tracked files and reachable Git history for common provider/GitHub/cloud token formats, compact JWTs, private-key headers, and likely credential assignments. It reported zero matches. The scan emitted paths/categories only and no secret values.
- No suitable dedicated secret scanner (for example, Gitleaks) is installed. The pattern scan is not equivalent to a full entropy-aware secret scanner; secret scanning is therefore **incomplete**, not certified clean.
- `.gitignore` excludes `.env`, `.env.*` with only `.env.example` allowed, virtual environments, caches, build outputs, generated test outputs, and data/artifact subtrees. The two local E2E/staging dotenv configurations are ignored. `git ls-files` found only the two example environment templates among dotenv files. The untracked `freshmind-runtime-artifacts.zip` was preserved and was not part of the tracked-file secret scan; review its contents before any future Git addition.
- The root `.env` was not read or changed. No credentials were rotated or overwritten.

### GitHub Actions

- `.github/workflows/ci.yml` is the only workflow found. PyYAML parsed it successfully and confirmed `python`, `frontend`, and `containers` jobs. No installed `actionlint`, `zizmor`, or equivalent GitHub-specific validator was available, so workflow semantic validation is **incomplete**.
- CI specifies Python 3.11 and Node 24, installs the project extras and `npm ci`, then runs `pip check`, Ruff lint/format, Alembic upgrade/check, pytest excluding `real_data`, frontend typecheck/lint/unit/build. Python dependencies include pinned CPU Torch 2.7.1. The PostgreSQL job uses an ephemeral pgvector service, a disposable test-only identity, host port 55432, `APP_ENV=test`, and `FRESHMIND_TEST_DATABASE_URL`; it does not point at Neon or a production URL. CI database tests are isolated to that service.
- Added explicit workflow-level `permissions: contents: read`. Existing `actions/checkout@v4`, `setup-python@v5`, and `setup-node@v4` references are major tags rather than immutable commit SHAs; this remains a supply-chain hardening opportunity. The `containers` job builds Dockerfiles, but no workflow was triggered and no Docker command was run in this audit.
- Local workflow evidence: YAML parse **PASS**. A GitHub Actions schema/semantic validator was unavailable.

### Production hosting and configuration

- Vercel SPA rewrite exists in `frontend/vercel.json`. No Render service configuration or `render.yaml` exists. The Vercel production build must set `VITE_API_BASE_URL` to the HTTPS Render API origin; frontend code appends `/api/v1`.
- The backend must start with a platform command equivalent to `python -m uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT --no-access-log`. The repository’s local default host is loopback, so Render must override it. Readiness is `/health/ready`; it checks database readiness and an active artifact publication.
- The app requires all runtime artifacts at the configured artifact root. No Render persistent disk or artifact bootstrap mapping is configured. The full verified artifact bundle and pinned embedding cache must be placed on a persistent mounted disk before the FastAPI process starts; build and pre-deploy access to that mount must not be assumed. Startup on a fresh host is not verified.
- Configure exact production values in the hosting secret/environment UI, not Git: `APP_ENV`, `APP_NAME`, `APP_HOST`, `APP_PORT`, `LOG_LEVEL`, `DATABASE_URL`, `JWT_SECRET_KEY`, `JWT_ISSUER`, `JWT_AUDIENCE`, `JWT_ACCESS_TOKEN_EXPIRE_MINUTES`, `CORS_ALLOWED_ORIGINS`, `ARTIFACT_ROOT`, `RAG_ENABLED`, `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, `OPENROUTER_BASE_URL`, `OPENROUTER_TIMEOUT_SECONDS`, `OPENROUTER_MAX_OUTPUT_TOKENS`, `EMBEDDING_MODEL`, `EMBEDDING_MODEL_REVISION`, `RAG_TOP_K`, `RAG_MAX_CONTEXT_TOKENS`, and `RAG_MAX_TOOL_CALLS`. Set `VITE_API_BASE_URL` in Vercel at build time. Use the isolated staging Neon branch only after explicitly selecting and validating it; use TLS-required PostgreSQL URLs, a strong unique JWT secret, and the exact HTTPS frontend origin for CORS. No database URL or secret value was inspected in this audit.
- The checked-in environment templates contain local development placeholders. No production/test URL was found in tracked hosting configuration, but actual Render/Vercel environment settings, Neon branch identity, TLS behavior, and secret strength remain **unverified**.

### Copilot provider status

- The last recorded configured `openrouter/free` generation attempt returned the sanitized `provider-error` fallback, with no provider-returned model identifier. Retrieval, local citations, and tool execution passed in the isolated local E2E suite without provider credentials. No additional provider request was made.
- Local grounded retrieval and tool workflow can operate without external generation. OpenRouter generation is an external feature requirement only if deployment is advertised as providing generated answers; until a single safe configured request returns a model identifier, that advertised behavior remains unverified. Do not repeat requests or route to a paid model without explicit authorization.

### Regression evidence and commands

Fresh checks run during this security audit:

- `python -m pip check` — **PASS**, no broken requirements.
- `npm.cmd ls --all --depth=0` and targeted `npm.cmd ls react-router-dom vite react react-dom --all` — **PASS**, installed tree resolves cleanly; React Router 7.18.8 and Vite 8.4.5.
- PyYAML parse of `.github/workflows/ci.yml` — **PASS**, three jobs parsed and read-only `contents` permission confirmed.
- `git diff --check` — **PASS**.
- `npm.cmd audit --json` — **BLOCKED**, npm advisory endpoint unavailable.
- `.venv\Scripts\python.exe -m pip_audit --version` — **BLOCKED**, module unavailable.
- `python -m pip install PyJWT==2.15.1` — **BLOCKED**, sandbox network denied PyPI access; dependency files were left unchanged.
- Dedicated secret scanner and GitHub Actions validator — **BLOCKED**, no suitable local executable available.

Previously completed checks are historical evidence, not rerun here: both Playwright specs passed against the isolated `freshmind_e2e` database; the Uvicorn HTTP smoke covered health/readiness and the API operations recorded in the prior section; frontend typecheck, lint, 21 unit tests and the 2,887-module production build passed; prior Python/ML/backend checks remain as individually recorded above. No new model training or database operation was performed for this audit.

### Changes and remaining release gates

- This audit changed only `.github/workflows/ci.yml` by adding least-privilege `contents: read`. All prior modified and untracked files were preserved. No dependency pin was changed. No commits, pushes, hosting changes, or deployments occurred.
- Before deployment, obtain a functioning advisory scan and resolve/verify the PyJWT pin (then rerun auth tests and `pip check`), run npm advisory scanning when its endpoint is available, run a dedicated secret scanner on tracked files/history, validate CI with a GitHub-aware validator, configure and verify actual Render/Vercel environment settings and persistent artifact storage, and decide whether provider-backed generation is a release requirement. Do not treat local test success as verification of hosting configuration.

**Final verdict: NOT READY FOR DEPLOYMENT.** Dependency vulnerability scanning is incomplete and the PyJWT pin is behind reviewed patched releases; dedicated secret and workflow validation are unavailable; production hosting settings, isolated hosted staging database identity, artifact persistence/startup, and provider-backed generation remain unverified. Change this verdict only after the listed critical evidence is completed without accessing production data.

### Audit-report clarifications

- The historical full ML/offline run recorded above remains `325 passed, 21 deselected, 2 failed` at the unchanged available-memory preflight; both affected tests passed when rerun individually after available RAM recovered. The backend offline post-fix run was `23 passed, 7 deselected` in 13.40 seconds, plus one focused database-target test passed. The prior selected PostgreSQL suite recorded four passes in 632.39 seconds. These are historical results and were not rerun during this security audit.
- The final isolated Playwright run recorded two passing specs. The prior Uvicorn smoke recorded HTTP 200 for liveness/readiness, public stats, registration, login, authenticated identity, forecast access, inventory, and Copilot status; prior report documents successful or expected authorization-boundary exercises for all 38 API operation IDs. This does not cover every parameter combination.
- Secret-scan scope clarification: likely credential-assignment patterns were checked in current tracked contents; reachable Git history was searched for common concrete provider/GitHub/cloud token formats, private-key headers, and compact JWT patterns. No match was found. Dedicated secret scanning remains necessary.
- Change-scope clarification: besides this requested report append, the only configuration/code change in this security audit was adding `contents: read` to `.github/workflows/ci.yml`. No application source, dependencies, database configuration, or hosting configuration changed.

## Final Security Remediation Continuation — 29 December 2026

This continuation supersedes earlier statements in this report that PyJWT remained pinned at 2.10.1, that a Python scanner was unavailable, or that actionlint was unavailable. Historical application test results remain separately labeled. The only database target considered was the isolated local E2E database configuration; its PostgreSQL endpoint timed out. No database writes, migrations, Neon access, port 5432 connections, root `.env` reads, commits, pushes, or deployments occurred.

### PyJWT and authentication verification

- Updated the exact project pin in `pyproject.toml` from `PyJWT==2.10.1` to `PyJWT==2.15.1`. There is no Python lock file in this repository; the frontend `package-lock.json` is unrelated and unchanged. Installed PyJWT is 2.15.1.
- Reviewed [GHSA-jq35-7prp-9v3f](https://github.com/advisories/GHSA-jq35-7prp-9v3f), patched in 2.13.0, and [GHSA-pxh4-856f-4h89](https://github.com/advisories/GHSA-pxh4-856f-4h89), patched in 2.14.0. Both concern PyJWK/JWKS verification. The app’s inspected `backend/app/auth.py` uses HS256 with a fixed secret, `algorithms=["HS256"]`, issuer and audience checks, required `exp`, `iat`, `sub`, `jti`, `iss`, `aud` claims, and an `AuthSession` lookup that enforces expiry and revocation. It does not use PyJWK/PyJWKClient. PyJWT 2.15.1 is beyond both patched versions and is no longer listed by the final pip-audit scan.
- Added an offline regression test covering successful token round-trip, rejection of HS512, wrong issuer, missing `jti`, and expired tokens. Focused result: `1 passed`.
- Backend offline suite after the dependency updates: `26 passed, 7 deselected` in 6.46 seconds; the deselections are PostgreSQL or real-data tests. One existing Starlette/AnyIO deprecation warning remains. `pip check`: **PASS**, no broken requirements.
- Attempted the DB-backed `test_complete_workflow` only with the isolated E2E config selected. The test failed at the initial readiness check with HTTP 503. A subsequent read-only connection attempt to that configured E2E endpoint timed out. The test failed before registration or any write. No DB-backed JWT/API integration result is claimed.

### Python vulnerability audit

- Scanner: `pip-audit 2.10.1`, advisory lookup completed. The first scan found 69 advisory records in 6 packages, including stale local build tools. Updated the local virtualenv `pip` tool from 24.0 to 26.3.1 and the project build-system pin from setuptools 80.9.0 to 84.1.0. The latter addresses the reviewed low-severity [GHSA-xmj3-9gf7-h52w](https://github.com/advisories/GHSA-xmj3-9gf7-h52w), fixed in 84.1.0. The project wheel built successfully with setuptools 84.1.0. The pip update affects only the ignored local virtualenv; `pip` is not a project dependency pin.
- Final scan: **54 advisory records in 4 packages**. PyJWT, pip, and setuptools no longer appear. The scanner skipped the local `freshmind-ai` editable project and `torch 2.7.1+cpu`, which it could not resolve on PyPI; Torch therefore remains unaudited by this run.
- Remaining findings: Pillow 13.0.0 (`CVE-2026-137940`, no fix version reported by pip-audit); sentence-transformers 3.4.1 (one record, reported fix 5.6.0); Starlette 0.46.2 (14 records, fixes reported across 0.47.2 and later branches); Transformers 4.49.0 (38 records, fixes span 4.50.0 through 5.25.0, with some records showing no fix). Some identifiers are duplicated aliases in the scanner output. No broad RAG/ML or framework update was made because the pins are coupled to the existing FastAPI and embedding/model stack; compatibility and artifact/cache behavior need a separate tested update. These unresolved scanner findings block a clean security verdict.

### Node and secret scanning

- `npm.cmd audit --json` completed against the registry: **0 vulnerabilities** across 300 resolved dependencies (49 production, 251 development, 47 optional, 11 peer; npm’s categories overlap). No Node dependency change was needed.
- Dedicated scanner: `detect-secrets 1.5.0`, default scan of Git-tracked working-tree files. It reported 79 heuristic matches. The findings were reviewed without printing candidate values: they correspond to example/test credentials, test password keywords, high-entropy configuration/notebook data, and checksum/model-revision-like strings. No confirmed live credential was identified. This scan did not inspect untracked files or full Git history. The prior custom history pattern sweep reported zero matches for common provider/GitHub/cloud token formats, private-key headers, and compact JWT patterns. Dedicated history scanning remains an action for a full Gitleaks/TruffleHog-capable environment.
- `.gitignore` still excludes local `.env*` files except `.env.example`, caches, generated outputs and local data/artifact trees. No secret value was printed, rotated, or overwritten.

### GitHub Actions and published state

- Downloaded official actionlint v1.7.12 to the system temporary directory, verified the binary SHA-256 against the release’s checksum file, and ran it against `.github/workflows/ci.yml`: **PASS**. No workflow was triggered.
- The local CI workflow retains the isolated PostgreSQL service mapped to host port 55432, uses only disposable CI credentials and `FRESHMIND_TEST_DATABASE_URL`, and has explicit `contents: read`. It does not target Neon or port 5432.
- Read-only `git ls-remote origin refs/heads/main` returned `72ae56c8e8b98df347845ae277e34b66cbc6a02e`, the same as local HEAD. The current workflow, dependency-pin and test changes are local, uncommitted work and are not present on the published remote ref. No fetch or push occurred.

### Hosting configuration and exact remaining requirements

- Vercel configuration is the SPA rewrite in `frontend/vercel.json`. No Render configuration file exists. No Vercel or Render project settings were inspected or changed.
- Still unverified: a Render Web Service using the repository root and an explicit Uvicorn command binding `0.0.0.0` to `$PORT`; health/readiness path `/health/ready`; persistent-disk mount and artifact/embedding-cache seeding before application startup; staging database branch identity and TLS; the production Render environment variable values and strong JWT secret; exact HTTPS CORS origin; Vercel’s `VITE_API_BASE_URL` pointing to the intended staging API. No disk, hosted service, database branch, or paid resource was created.

### Required actions and verdict

1. Resolve or explicitly accept the 54 Python advisory records: coordinate a compatible FastAPI/Starlette upgrade; plan and test the Transformers/sentence-transformers migration against the pinned model cache and embedding output; check for a Pillow fix; obtain a scanner path that can assess the CPU Torch wheel and local project.
2. Run DB-backed auth/API regression only after the isolated `freshmind_e2e` service is available again; verify scoped test cleanup and retain the passing offline JWT/backend results above.
3. Run full Git-history secret scanning with Gitleaks/TruffleHog in a supported environment and review the 79 detect-secrets findings in context without disclosing values.
4. Configure and verify Render/Vercel staging settings, persistent artifact storage, TLS, CORS, readiness and frontend API URL before any deployment request.

**Final verdict: NOT READY FOR DEPLOYMENT.** PyJWT and setuptools fixes are verified, npm audit and actionlint pass, and the offline backend suite passes. The Python audit still reports 54 records across four packages and cannot audit Torch; DB-backed integration is blocked by the unavailable isolated E2E database; full history secret scanning and actual hosting settings remain unverified. No commit, push, or deployment occurred.

## Final Dependency Remediation and Release Gates — 29 December 2026

This section supersedes earlier statements that PyJWT, secret scanning, isolated E2E, or actionlint remained unverified. No database was deleted, recreated, migrated, or reset; no port 5432, Neon, root `.env`, hosting dashboard, commit, push, or deployment was used.

### Python advisory compatibility matrix

`pip-audit 2.10.1` completed a PyPI lookup after the earlier PyJWT/setuptools remediation and reported 54 records across four packages. Duplicate aliases are grouped below. pip-audit does not emit severity; severity is only stated where an official GitHub advisory result was obtained. Unshown severity is unverified, not presumed low.

| Package/version | Directness and active path | Deduplicated advisory IDs and first patched version | Compatibility decision |
|---|---|---|---|
| Pillow 13.0.0 | Transitive via matplotlib and sentence-transformers. No direct PIL/ImageMath use found in app source. | CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9 — Moderate; no released fix reported. | No patched release available. Keep as unresolved; app does not invoke the vulnerable ImageMath operation. [Advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9). |
| sentence-transformers 3.4.1 | Direct optional `rag`; active embedding and retrieval model load in `backend/app/knowledge.py`. | PYSEC-2026-4164 / CVE-2026-68770 / GHSA-jhr6-gm9c-rqjv — Critical; fix 5.6.0. | Major active-runtime bump; requires cache, embedding dimensions, retrieval and API regression. Not changed without validated install/test. [Advisory](https://github.com/advisories/GHSA-jhr6-gm9c-rqjv). |
| Starlette 0.46.2 | Transitive from direct FastAPI 0.115.12; active for all HTTP routing/middleware. | CVE-2025-54121 / GHSA-2c2j-9gv5-cj73 — fix 0.47.2; CVE-2025-62727 / GHSA-7f5h-v6xp-fcq8 — 0.49.1; CVE-2026-48710 / GHSA-86qp-5c8j-p5mr — Moderate, 1.0.1; CVE-2026-48818 / GHSA-wqp7-x3pw-xc5r — High, 1.1.0; CVE-2026-48817 / GHSA-x746-7m8f-x49c — Moderate, 1.1.0; CVE-2026-54283 / GHSA-82w8-qh3p-5jfq — High, 1.3.1; CVE-2026-54282 / GHSA-jp82-jpqv-5vv3 — Low, 1.3.0. | FastAPI 0.115.12 metadata caps Starlette below 0.47.0. Fix requires coordinated FastAPI/Starlette update and full API/E2E checks; no unsupported Starlette override. [Host validation](https://github.com/advisories/GHSA-86qp-5c8j-p5mr), [Windows StaticFiles SSRF](https://github.com/advisories/GHSA-wqp7-x3pw-xc5r), [form DoS](https://github.com/advisories/GHSA-82w8-qh3p-5jfq), [URL authority](https://github.com/advisories/GHSA-jp82-jpqv-5vv3). |
| Transformers 4.49.0 | Direct optional `rag`, also transitive through sentence-transformers; active local model loading. A pinned model revision and disabled remote code reduce some paths but do not clear advisories. | 24 unique advisories (38 scanner records): PYSEC-2025-217/CVE-2025-14929 — no fix; PYSEC-2026-1984/CVE-2025-1194/GHSA-fpwr-67px-3qhx — 4.50.0; PYSEC-2025-40/CVE-2025-2099/GHSA-qq3j-4f4f-9583 — 4.50.0; PYSEC-2026-1979/CVE-2025-3262/GHSA-489j-g2vx-39wf — 4.51.0; PYSEC-2026-1987/CVE-2025-3263/GHSA-q2wp-rjmx-x6x9 — 4.51.0; PYSEC-2026-1985/CVE-2025-3264/GHSA-jjph-296x-mrcr — 4.51.0; PYSEC-2026-1986/CVE-2025-3777/GHSA-phhr-52qp-3mj4 — 4.52.1; PYSEC-2026-1977/CVE-2025-3933/GHSA-37mw-44qp-f5jm — 4.52.1; PYSEC-2026-1983/CVE-2025-5197/GHSA-9356-575x-2w9m — 4.53.0; PYSEC-2026-1981/CVE-2025-6638/GHSA-59p9-h35m-wg4g — 4.53.0; PYSEC-2026-1988/CVE-2025-6051/GHSA-rcv9-qm8p-9p6j — 4.53.0; PYSEC-2026-1980/CVE-2025-6921/GHSA-4w7r-h757-3r74 — 4.53.0; PYSEC-2026-2288/CVE-2026-1839/GHSA-69w3-r845-3855 — 5.0.0; PYSEC-2025-214/CVE-2025-14926 — no fix; PYSEC-2025-218/CVE-2025-14930 — no fix; PYSEC-2025-211/CVE-2025-14920 — no fix; PYSEC-2025-212/CVE-2025-14921 — no fix; PYSEC-2025-213/CVE-2025-14924 — no fix; PYSEC-2025-215/CVE-2025-14927 — no fix; PYSEC-2025-216/CVE-2025-14928 — no fix; PYSEC-2026-2289/CVE-2026-4372/GHSA-29pf-2h5f-8g72 — 5.3.0; PYSEC-2026-2290/CVE-2026-5241/GHSA-fgcw-684q-jj6r — 5.5.0 reported; PYSEC-2026-3929/CVE-2026-9856/GHSA-xrqw-3rrv-vx5w — 5.10.0; PYSEC-2026-4174/CVE-2026-80047/GHSA-x9r9-c232-4q39 — no fix; CVE-2026-145808/GHSA-p9cj-vqc4-6qf6 — 5.25.0. | Fixes span Transformers 4.50–5.25, with records lacking fixes. Not one safe patch bump. Existing model/cache needs candidate-line testing first. Severity was not present in scanner JSON and was not individually verified for every record; unresolved. [Reviewed ReDoS advisory](https://github.com/advisories/GHSA-jjph-296x-mrcr), [RCE advisory](https://github.com/advisories/GHSA-29pf-2h5f-8g72). |

**Audit limitations:** pip-audit skipped `torch 2.7.1+cpu` because that platform-tagged local distribution did not resolve as a PyPI project version, and skipped editable `freshmind-ai` because it has no registry identity. Torch is directly pinned for deep-learning and used by forecast/calibration/explanation paths. This is not evidence either is clean. `pip check` validates dependency consistency, not security. No dependency was upgraded in this continuation because the proposed framework/RAG changes require a candidate environment and regression tests; PyJWT 2.15.1 and setuptools 84.1.0 changes remain verified as documented above.

### E2E and database

- Read-only identity query confirmed `freshmind_e2e`, `127.0.0.1:55432`, UTF8, owner `freshmind`.
- Final Playwright rerun: **2 passed** (Copilot and workflow). An earlier attempt had transient browser network suspension and a busy explanation worker; rerun passed without changing assertions. Provider was disabled, so this verifies local retrieval/tools, not provider generation.
- Final read-only counts: test users 0, auth sessions 0, Copilot conversations 0, saved scenarios 0. One `audit_events` row remained and was preserved because ownership was not proven. Cleanup was scoped to test-owned records; no global cleanup.
- A later `pg_ctl status` did not recognize the postmaster for the configured data directory despite the successful SQL probe. No stop/kill was attempted against an unidentified process. Clean shutdown is unverified.

### Secret scanning

- Gitleaks 8.30.1 official binary checksum verified; full reachable Git history scan covered 14 commits/about 4.04 MB and exited successfully with no leaks. Output was redacted; no secret values were printed.
- detect-secrets 1.5.0 scanned tracked working-tree files and reported 79 heuristic matches. Context review categorized them as test/example placeholders, test password text, model hashes/revisions, checksums, or high-entropy non-secret notebook/config data. No confirmed live credential. This is not proof about unreachable history or ignored files.

### Hosting and provider

No Render/Vercel dashboard was accessed. Manual staging steps: configure Render from repository root; install required backend/RAG/deep-learning extras; start Uvicorn bound to `0.0.0.0:$PORT`; readiness `/health/ready`; mount persistent storage for artifact bundle and embedding cache and seed/checksum it before app startup; set `DATABASE_URL` only to the confirmed isolated staging Neon branch with TLS, strong unique `JWT_SECRET_KEY`, exact `CORS_ALLOWED_ORIGINS`, `APP_ENV`, `ARTIFACT_ROOT` and required runtime/RAG variables. Configure Vercel build `VITE_API_BASE_URL` to the intended HTTPS Render staging origin. Verify dashboard values, branch identity, readiness and browser flows there. Local config is not hosting evidence.

No provider request was made in this continuation. The prior single `openrouter/free` attempt returned a sanitized provider-error fallback and no model identifier. Provider-backed generation remains unverified; it is a gate if generated answers are advertised at launch.

### Final validation and remaining actions

- `.venv` Copilot/RAG offline tests: **21 passed, 2 deselected**, 1 existing Starlette/AnyIO deprecation warning, 9.73 seconds. An initial command used system Python and failed collection before running tests; the `.venv` rerun is authoritative.
- Previously recorded after PyJWT/setuptools: backend offline **26 passed, 7 deselected**; focused JWT **1 passed**; `pip check` **PASS**; wheel build **PASS**; Ruff and `git diff --check` **PASS**. No model training ran; full ML suite was not rerun because ML dependencies did not change.
- npm audit: **0 vulnerabilities**; actionlint 1.7.12: **PASS**; no workflow trigger.

Remaining actions: build/test a compatible FastAPI/Starlette and sentence-transformers/Transformers set; audit exact Torch wheel and editable package through suitable SBOM/scanner; finish severity review for every deduplicated Transformer advisory; confirm PostgreSQL process identity and preserve the unclassified audit event; configure and verify staging dashboards/artifact persistence; make one approved free-provider request only if generated answers are a launch requirement.

**Final verdict: NOT READY FOR DEPLOYMENT.** Critical sentence-transformers and other unresolved Python advisories, incomplete advisory severities/Torch audit, actual hosted configuration/artifact persistence, and (if advertised) live Copilot generation remain release gates.
## Final Consolidated Release and UI Polish — 29 December 2026

This is the latest continuation and supersedes prior release-gate status where it adds evidence. All prior sections remain intact. No database contents were changed, no port 5432/Neon/root `.env` was accessed, and no commit, push or deployment occurred.

### Professional frontend polish and verification

Appended a cohesive design-system layer to `frontend/src/styles.css`. The shared styling now gives the public landing and auth pages, authenticated shell/navigation, overview, demand/forecast analytics, inventory planner, explainability, saved scenarios, performance, settings, charts/tables, and Copilot consistent typography, spacing, borders, restrained shadows, button/input states, focus rings, loading/empty states, and mobile breakpoints. It keeps the existing green identity, reduces heading scale, contains wide tables for horizontal scrolling, and honors reduced-motion preferences. No React component, API contract, auth behavior, data source, or dependency changed.

- `npm.cmd run typecheck` — **PASS**.
- `npm.cmd run lint` — **PASS**.
- `npm.cmd test -- --reporter=dot` — first blocked by Windows EPERM while Vite wrote its transient config under `node_modules/.vite-temp`; the same test command with local filesystem permission — **PASS, 21 tests across 4 files**.
- `npm.cmd run build -- --outDir %TEMP%\freshmind-ui-polish-build-20261229` — same initial EPERM condition; rerun with local filesystem permission — **PASS**, 2,887 modules transformed and CSS/JS assets emitted to the unique temp directory. Existing `frontend/dist` was not targeted or overwritten.
- The previous 2-spec Playwright pass remains historical evidence and was not repeated for this stylesheet-only change.

### Corrected Python advisory inventory and exposure

The prior continuation’s Transformer unique-advisory count of 24 was an arithmetic error. The deduplicated total is **34 unique vulnerabilities** represented by **54 pip-audit records**: Pillow 1, sentence-transformers 1, Starlette 7, Transformers 25. CVE/GHSA/PYSEC aliases for one issue are one vulnerability. Installed versions remain Pillow 13.0.0, sentence-transformers 3.4.1, Starlette 0.46.2, Transformers 4.49.0.

- **Production exposure:** Pillow is transitive under base `matplotlib` and is present in a standard production install. The known ImageMath operation is not used in FreshMind application source; severity Moderate and no patched release was reported. Sentence-transformers and Transformers are declared in the optional `rag` extra, but `RAG_ENABLED` defaults true and Copilot embedding/retrieval imports sentence-transformers at runtime; they are operationally required for the full RAG feature when enabled. Sentence-transformers has one **Critical** issue fixed in 5.6.0. Starlette is transitive from the direct FastAPI pin and active for every API request. Torch is declared in `deep-learning`, directly used by neural forecast/explanation code, and also a transitive sentence-transformers dependency; the production feature set needs it.
- **Severity verified from reviewed upstream records:** Pillow CVE-2026-137940 is Moderate; sentence-transformers CVE-2026-68770 is Critical; Starlette CVE-2026-48710 is Moderate, CVE-2026-48818 High, CVE-2026-48817 Moderate, CVE-2026-54283 High, CVE-2026-54282 Low. For Transformers, reviewed records include CVE-2025-1194 Moderate, CVE-2025-2099 Moderate, CVE-2025-3263 Moderate, CVE-2025-3264 Moderate, CVE-2025-3777 Low, CVE-2025-3933 Moderate, CVE-2025-6051 Moderate, CVE-2025-6638 Moderate, CVE-2025-6921 Moderate, CVE-2026-1839 Moderate, and CVE-2026-4372 High / CVE-2026-5241 High. Severity for the remaining deduplicated rows is not asserted here because scanner output did not contain it and authoritative metadata was not fully obtained. No severity is inferred from the fix version.
- **Fix versions/options:** The earlier matrix lists each unique CVE/GHSA/PYSEC and first patched version. In summary, Starlette fixes start at 0.47.2 but its current FastAPI pin requires `<0.47.0`; later Host/header, Windows StaticFiles, request-form and URL issues require Starlette through 1.3.1. The sentence-transformers fix is 5.6.0. Transformers fixes span 4.50.0 through 5.25.0, with several records having no fix. Pillow has no released fix in the scan.
- Relevant reviewed sources: [sentence-transformers critical advisory](https://github.com/advisories/GHSA-jhr6-gm9c-rqjv), [Starlette form DoS](https://github.com/advisories/GHSA-82w8-qh3p-5jfq), [Transformers RCE advisory](https://github.com/advisories/GHSA-29pf-2h5f-8g72), [Transformers Trainer advisory](https://github.com/advisories/GHSA-69w3-r845-3855).

### Isolated candidate resolution and Torch audit

Created a separate Python 3.11 virtual environment and candidate requirements under system TEMP (no project files or working `.venv` changed). The candidate set evaluated was FastAPI 0.133.0 with Starlette 1.3.1; sentence-transformers 5.6.0 with Transformers 5.25.0; and Torch 2.7.1 plus the existing backend/ML direct pins. The first `pip --dry-run` was denied outbound socket access (`WinError 10013`, PyPI `/simple/fastapi/`); an elevated read-only retry stalled without producing a resolution report and was cancelled. Therefore **no candidate combination is confirmed resolved or compatible**, no package was installed/upgraded, and no candidate tests are claimed. Current metadata confirms FastAPI 0.115.12 requires `starlette>=0.40.0,<0.47.0`; sentence-transformers 3.4.1 requires `transformers>=4.41.0,<5.0.0` and `torch>=1.11.0`. These establish why an in-place Starlette-only bump or Transformers 5.x bump is invalid for the current pins.

The installed Torch distribution is `2.7.1+cpu`. pip-audit skipped it because the local build suffix is not a PyPI release identity; this is an audit coverage gap, not a clean result. A reliable next check is to generate an SBOM/PURL for `pkg:pypi/torch@2.7.1`, run a scanner against that normalized upstream release, and separately verify the CPU wheel’s origin/digest. A pip-audit requirement for upstream `torch==2.7.1` is another useful release-source check, but does not prove the exact CPU wheel build. Both require reachable package/advisory metadata; neither was completed here. The editable local project was similarly skipped because it has no registry identity.

### PostgreSQL 55432 process identity

Read-only checks now positively identify the listener as the isolated local E2E cluster:

- `netstat -ano -p tcp`: `127.0.0.1:55432` LISTENING, PID **28960**. `Get-NetTCPConnection` returned no row in this execution context; the TCP table from `netstat` did show the listener.
- Windows process metadata: PID 28960, `postgres.exe`, `C:\Program Files\PostgreSQL\18\bin\postgres.exe`; extracted command-line args identify `-D C:/Projects/AIML/freshmind-ai/data/postgres-staging` and `-p 55432`.
- The existing `postmaster.pid` in that exact directory contains PID 28960, that data directory and port 55432. No init or restart occurred.
- Read-only SQL via the existing ignored E2E test config returned database `freshmind_e2e`, server address `127.0.0.1`, port 55432, UTF8, owner `freshmind`.
- `pg_ctl status` still says no server running despite the matching listener/process/PID file. The cluster is nevertheless positively identified by independent evidence; no stop, restart or kill was attempted. SQL role cannot read `data_directory` via `current_setting`, so the path confirmation comes from process arguments and `postmaster.pid`.

The latest two-spec Playwright success and scoped cleanup counts remain historical evidence; tests were not rerun. The one unclassified audit-event row remains untouched.

### Render and Vercel checklist for manual dashboard setup

No hosting dashboard was inspected; these are configuration requirements, not verified settings.

**Render Web Service**

- Root directory: repository root (`.`); Python runtime: 3.11.
- Build command: `python -m pip install --no-cache-dir ".[backend,rag,deep-learning]"`.
- Start command: `python -m uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT --no-access-log` (Render supplies `$PORT`; the command must bind all interfaces).
- Health check path: `/health/ready` (it requires both DB readiness and a published artifact). `/health/live` is a liveness response only.
- Environment names: `APP_ENV=production`, `DATABASE_URL` for the specifically verified staging branch with TLS, strong unique `JWT_SECRET_KEY` (minimum 32 chars), `JWT_ISSUER`, `JWT_AUDIENCE`, `JWT_ACCESS_TOKEN_EXPIRE_MINUTES`, exact HTTPS `CORS_ALLOWED_ORIGINS`, `ARTIFACT_ROOT`, `RAG_ENABLED`, `EMBEDDING_MODEL`, `EMBEDDING_MODEL_REVISION`, and OpenRouter variables only if generated responses will be enabled. Set `LOG_LEVEL` intentionally. Do not put secrets in the repository/build logs.
- Persistent disk mapping: mount at `/var/data`, set `ARTIFACT_ROOT=/var`, so app paths resolve under `/var/data/processed/...`; required model cache resolves to `/var/data/processed/backend-local/hf-cache/hub`. Populate the entire checksummed artifact and pinned embedding cache before the real FastAPI start command. Files outside the mounted path are ephemeral. Render documentation says mounted-disk data persists through restarts/deploys; build and pre-deploy commands run without that disk, so neither can seed it. Render persistent disks require a paid service; no paid resource was created.
- Migration: do not run migrations from each web-service start. After manually confirming the staging DB target, run `alembic upgrade head` as an explicitly controlled one-off staging release operation; verify revision/schema and retain a tested forward-recovery plan. No migration was run in this task.

**Vercel project**

- Root directory: `frontend`; Framework Preset: Vite; install `npm ci`; build `npm run build`; output `dist` (existing `frontend/vercel.json` supplies SPA history fallback only).
- Set `VITE_API_BASE_URL` to the HTTPS Render API origin **without** `/api/v1` (the frontend appends that path). Use separate Preview and Production values; Preview must target staging, Production only the intended production API after that environment is independently provisioned. This variable is public in the built browser bundle, not a secret.
- Add the exact Vercel production origin to Render `CORS_ALLOWED_ORIGINS`; add only specific preview origins actually used. Do not use a wildcard.
- Manually verify Vercel root/build/output/env scope and Render env/disk/health/DB branch in each dashboard, then run staging smoke checks. No dashboard evidence is available yet.

Official docs: [Render persistent disks](https://render.com/docs/disks), [Render deploy and pre-deploy behavior](https://render.com/docs/deploys), and [Vercel build configuration](https://vercel.com/docs/builds/configure-a-build).

### Copilot launch decision

Source review confirms `generate()` is bounded by the configured HTTP timeout, checks the provider model is free before requesting, rejects nonzero reported cost, validates citations, and converts provider/network/malformed-response failures into sanitized statuses. `Copilot.answer()` performs local evidence retrieval first; with evidence but no provider, it returns a clearly labelled “External generation is unavailable” answer containing retrieved excerpts and citations. With no useful evidence it abstains. Thus local retrieval and tool execution remain functional without live generation; the previous E2E and offline tests exercised that path. Do not claim LLM-generated answers are verified.

No provider call was made because the previous single `openrouter/free` attempt already returned a provider error and no model id. No paid call was made. A fallback-only launch is technically possible if the product is described as retrieval-grounded evidence assistance and the unavailable external-generation status is visible; if product messaging promises generated chat answers, live generation is a release gate. This product-positioning condition is not settled by repository evidence.

### Current final verdict

**NOT READY FOR DEPLOYMENT.** Frontend polish and its typecheck/lint/unit/build results pass, and the local E2E PostgreSQL cluster is now identified. The critical sentence-transformers issue and remaining Python advisories have no tested compatible remediation; full severity review and exact Torch-wheel assessment are incomplete; and actual Render/Vercel settings and artifact persistence have not been verified. Fallback-only Copilot can be documented, but does not clear dependency or hosting gates.