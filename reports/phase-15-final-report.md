# FreshMind AI Phase 15 execution report

**Completion verdict: INCOMPLETE — verified local Copilot and MLOps implementation; documented external and native environment blockers.** The live OpenRouter generation criterion remains pending because the root `.env` has no usable `OPENROUTER_API_KEY` or `OPENROUTER_MODEL`. Native local pgvector and container build/smoke verification also remain pending because the isolated Windows PostgreSQL installation lacks the extension and Docker Engine is unavailable. Local exact dense retrieval, native Neon pgvector verification, structured tools, conversation isolation, artifact verification, drift diagnostics and the browser workflow were executed successfully. Mocked-provider tests are recorded separately from live generation.

Starting revision `8d146e9` on `main` with a clean working tree. Existing Phase 13–14 backend/frontend contracts, Neon configuration and 100,000 local forecasts were preserved. No reserved outcome, sealed evaluation dataset, model retraining, commit, push, deployment or Phase 16 implementation occurred.

## Architecture and corpus

Implemented `backend/app/knowledge.py`, `copilot.py`, `operations.py`, Alembic revision `0002`, new model tables, Copilot frontend and MLOps workflow scripts. The architecture combines a versioned allowlisted Markdown corpus, PostgreSQL full-text retrieval, normalized CPU embeddings, deterministic exact-vector scoring and reciprocal rank fusion, alongside typed read-only structured tools. The final active local corpus is 17 approved documents and 189 chunks. It uses `sentence-transformers/all-MiniLM-L6-v2` at pinned revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`, 384-dimensional normalized vectors, CPU Torch and 16-item batches. No arbitrary file, SQL, command or write tool is exposed. Question, citation, context, turn and conversation response schemas are typed. A conversation request cannot select another user identity; saved scenarios are checked by authenticated owner. Evidence includes section, excerpt, source fingerprints, publication, rank and similarity where applicable. The explicit corpus excludes sealed outcomes, raw data, credentials and private conversations.

Initial index publication computed 188 embeddings in 220.392 worker seconds (approximately 0.85 chunks/s including model download/import and database writes). The supervised operation took 223.750 seconds with peak RSS 698,834,944 bytes. The first attempt timed out during download; the supported Xet transport recovered the transfer. Incremental publication of changed approved documentation computed only three embeddings, took 9.099 worker seconds, and peaked at 548,376,576 bytes. Final publication ID `68ebae15a396a7ae0a6a58d23f369dc084cb951d242363b85a8cc9cda02ec9c6`. Idempotent reuse and rollback of changed corpus generations were tested. The sentence-transformer input is capped at 256 tokens, with full longer excerpts retained for lexical retrieval and citations.

## PostgreSQL and pgvector

The isolated local PostgreSQL migration succeeded and Alembic consistency checks passed. The local service does not offer the pgvector extension, so exact local dense scoring is performed against persisted normalized PostgreSQL arrays. Neon client TLS succeeded, the authorized development database initially had migration `0001`, and non-destructive migration `0002` plus ORM consistency passed. `CREATE EXTENSION IF NOT EXISTS vector` succeeded on Neon. Both native cosine-distance and native 384-dimensional real-array-to-vector cast/cosine smoke queries returned the expected zero distance for identical vectors. No local forecast or entire corpus was uploaded to Neon. Native local pgvector remains unavailable; the supplied separate Compose pgvector configuration and CI test cover its intended reproducible environment.

## Retrieval and answer evaluation

The [RAG evaluation report](rag-evaluation-report.md) records the frozen 54 questions, exact denominators and unchanged evaluation strategy. There are 36 knowledge queries and 18 route cases, with a ten-question knowledge holdout. Final metrics at K=5:

| Metric | Keyword | Local exact hybrid |
| --- | ---: | ---: |
| Expected source recall / hit rate | 94.44% (34/36) | 80.56% (29/36) |
| Precision | 26.67% | 25.56% |
| Mean reciprocal rank | 0.63519 | 0.50324 |
| Holdout recall | 100% | 60% |
| Mean retrieval latency | 47.08 ms | 360.72 ms |
| Subsequent-query mean latency | 45.14 ms | 112.86 ms |

The dense cold query, including embedding import/model load, took 9.036 seconds; the supervised evaluation took 17.687 seconds at peak RSS 546,041,856 bytes. Keyword ranked expected sources more effectively under this measured configuration. The current hybrid result is reported without a positive improvement claim. Each mode produced 180 citation IDs across its 36 queries, unique within each response and generated from retrieved database evidence. Routing accuracy was 18/18. Citation identifier validation rejects fabricated IDs, and structured parity checks reconcile exact forecast, optimizer and selected-scenario explanation values. An example store 0/product 4 Ridge A forecast is 2.38289 normalized units as displayed; the browser scenario of 0.75 stock and 0.5 incoming returns 1.65045 displayed suggested units. The exact optimizer response, including all inventory fields, was compared with the ordinary authenticated API. Attribution returned all 18 Ridge features and the selected scenario matched the calculated recommendation.

The official OpenRouter public model catalog was reachable, returning 14 zero-priced `:free` IDs when checked. The backend requires a configured free ID and key, validates zero prompt/completion pricing and sends bounded requests to the official endpoint only. Synthetic provider contract tests cover valid citations, fabricated citations, timeout, rate-limit and paid-model rejection. Live credentials were absent on repeated checks, so no actual generation was executed. Live-provider model, generation latency, factual accuracy and unsupported-claim measurements have no eligible denominator. The local UI explicitly displays unavailable external generation and uses verified excerpts and local numerical services. [OpenRouter free-model guidance](https://openrouter.ai/collections/free-models)

## Conversation security and browser verification

Conversations and complete question/answer turns are persisted transactionally in PostgreSQL. Ownership isolation, conversation limits, explicit deletion, duplicate request retry, conflicting request ID rejection, malicious sealed-outcome/command requests, invalid credentials in prompt, worker busy/disabled behavior and server-side session revocation were exercised. The browser uses single-purpose memory bearer credentials, bounded request timeout and the same request UUID for an identical retry. Malicious content remains untrusted text. Scenario-specific explanation uses existing detailed attribution and direct optimizer results under the selected inventory assumptions. External generation receives only methodology question/shared excerpts; private structured numerical requests remain local. No private identity labels or prompts appear in aggregate operational metrics.

The final real Copilot Playwright workflow passed in 15.8 seconds, with 17.0 seconds runner elapsed. It used normal local Uvicorn and Vite entry points, actual corpus, actual forecasts, actual optimizer, authenticated persistence, cross-user rejection, refusal of the sealed-data request and logout. Browser console diagnostics were zero in the passing workflow. Desktop and 390-pixel mobile captures were visually inspected. Five synthetic Phase 15 browser-test accounts and associated disposable records were removed. Forecast count remained 100,000 and active knowledge count 189. The final monitored backend process-tree peak during the real browser workflow was 957,935,616 bytes, below the 2.5 billion-byte ceiling. The server and Vite verification instances were stopped.

Representative authenticated in-process HTTP API calls after the full regression measured 74.12 ms for forecast retrieval (35 ms recorded turn processing), 38.89 ms for inventory optimization (10 ms turn processing) and 48.65 ms for paired forecast comparison (14 ms turn processing). These are observed local measurements with the verified database. The temporary measurement account and conversation were removed. External generation latency remains unavailable.

Genuine screenshots: [Copilot desktop](phase15-screenshots/copilot-desktop.png), [Copilot mobile](phase15-screenshots/copilot-mobile.png), [retrieved evidence](phase15-screenshots/copilot-evidence-desktop.png), [actual inventory result](phase15-screenshots/copilot-inventory-desktop.png). The compact chat includes a responsive conversation list, suggested questions, context controls, source disclosures, highlighted numerical blocks, a bounded scrolling message area, keyboard composer, error states and generation availability. The shared API/session coverage is preserved; Copilot UI unit tests additionally check retry behavior and rendering.

## MLOps and drift

`scripts/verify_release.py` passed against the actual final Ridge and LSTM model bundles, all verified artifact checksums, reconstruction/calibration provenance, and 50,000 forecast records per model with 100,000 recommendation and explanation summaries. Both models were refit on 3,100,000 eligible historical training rows before this phase. The actual Ridge hyperparameter is alpha 10.0; the DL-B configuration uses lookback 28, hidden dimension 16, batch size 512 and two epochs. The registry receipt includes full configuration and checksums, evaluation scope, dataset revision, model versions and artifact compatibility. The final supervised registry run took 5.750 seconds and peaked at 281,960,448 bytes. Knowledge active-publication rollback and compatible release activation rollback were verified against disposable transactions. Existing artifacts were preserved.

`scripts/monitor_models.py` compares May 1–7 with May 23–29 for historical daily distributions (350,000 observations per window). Missing-value rates were zero across all eight measured historical fields in both windows. PSI values were observed sales 0.0102, reconstructed demand 0.0033, stockout hours 0.0360, discount 0.0204, historical support 0.0236, uncertainty width 0.0341 and insufficient hours 0.0000. Average temperature PSI was 6.8838, flagged for investigation. DL-B forecast distribution PSI between unlabeled May 30 and June 6 (50,000 each) was 0.00144. Fully unflagged historical development proxy residual PSI between May 9–15 and May 23–29 (200,737 and 211,797 targets) was 0.00665, stable. The final monitored drift run took 3.469 seconds at peak RSS 285,569,024 bytes. These are historical distribution checks and do not establish production performance changes. Aggregate operational counters include API outcomes, latency, authentication failures, Copilot and retrieval latency, provider and tool errors. No continuous production monitoring is claimed.

## Packaging and CI

Added CPU backend and frontend/nginx Dockerfiles, a separate pgvector PostgreSQL 18 Compose volume, `.dockerignore`, and GitHub Actions configuration for Python, migrations, local PostgreSQL fixture, frontend checks and image builds. Compose configuration and workflow YAML were locally validated. The existing local Docker CLI/Compose plugin is available but `docker info` fails because the Docker Engine named pipe does not exist. No actual container image build or container smoke run was possible. No remote GitHub Actions run was triggered. Local PostgreSQL migrations, real application startup, test fixtures and frontend production build provide independent verification.

## Engineering verification

Final frontend typecheck, lint, 21 Vitest tests, production build and real browser test passed. Whole-frontend coverage is 50.30% statements, 51.65% lines and 47.25% branches. Copilot component coverage is 71.79% statements, 74.54% lines and 58.65% branches. API client statements, lines and branches remain 100%; authentication statements 96.96%, lines 100%, branches 75%. Aggregate API/session coverage remains above the established Phase 14 target. The same request UUID is reused after a simulated failed submission and the server confirms exactly one completed turn.

The final supervised offline Python regression passed **332 tests**, with 14 real-data tests deselected, in 549.39 seconds (553.109 seconds supervised, peak process-tree RSS 1,332,514,816 bytes). The separately authorized explanation reproducibility integration passed one test in 104.06 seconds (107.547 seconds supervised, peak tree RSS 1,607,630,848 bytes). Final coverage combines the two runs, without production exclusions.

| Coverage gate | Required | Final measured | Result |
| --- | ---: | ---: | --- |
| Overall statement | 93% | 95.38% | Pass |
| Overall branch | 80% | 86.02% | Pass |
| Overall combined | 90% | 93.26% | Pass |
| Backend combined | 90% | 93.27% | Pass |
| Forecasting combined | 90% | 90.70% | Pass |
| Reconstruction combined | 90% | 93.88% | Pass |
| Deep learning combined | 90% | 96.63% | Pass |
| Optimization combined | 90% | 94.64% | Pass |
| Explainability combined | 90% | 96.83% | Pass |
| Copilot combined | 90% | 94.33% | Pass |
| Knowledge combined | 90% | 96.58% | Pass |
| Operations combined | 90% | 95.52% | Pass |
| MLOps drift combined | 90% | 97.56% | Pass |

Ruff lint, Ruff format (236 files), `pip check`, TypeScript, frontend lint and production build, Compose configuration, workflow YAML parse and `git diff --check` passed. An upstream Starlette AnyIO warning was observed and the separate analytical integration appropriately warned its Python backend module was not imported in that run; the appended coverage retained the backend regression data. No exclusions were introduced. All supervised analytical operations stayed within the existing 2.5 billion-byte RSS ceiling.

## Reproduction and remaining blockers

Use the [RAG architecture](../docs/rag-architecture.md), [Copilot guide](../docs/copilot-guide.md), [MLOps instructions](../docs/mlops.md) and [retrieval evaluation](rag-evaluation-report.md). The local normal development endpoints are `http://127.0.0.1:5173/app/copilot` and `http://127.0.0.1:8000/docs`. Populate `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` in the root private `.env` with a catalog-verified free ID, then run the live answer benchmark. Native local pgvector migration/search and container smoke require a compatible installed extension or available Docker Engine. No credentials or externally generated claims have been invented.

Changed the backend application, managed migration, tests, dependency/configuration examples, frontend routes and Copilot components, Docker/Compose/CI files, new registry/retrieval/drift scripts, documentation, reports and four genuine screenshots. All work is uncommitted on `main` at `8d146e9`. No push, deployment or Phase 16 implementation was performed.

Recommended commit message: `feat: integrate evidence-grounded Copilot and reproducible MLOps workflows`.
