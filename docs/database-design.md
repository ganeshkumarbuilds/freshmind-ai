# PostgreSQL design

The Phase 13 implementation follows this logical design. Analytical Parquet holds the immutable source snapshot, full hourly arrays, quality flags, fold-specific recovered histories, features and backtest outputs. PostgreSQL serves published forecasts, user access and saved decisions. Bounded historical reads provide daily aggregates. A replayable manifest maps each import to its Parquet revision. The authoritative implemented schema is `backend/app/models.py` with managed migration `backend/alembic/versions/0001_initial_postgresql_schema.py`. See [database integration](database-integration.md) for the actual serving schema and publication workflow.

Phase 15 migration `0002` adds `knowledge_publications`, `knowledge_documents`, `knowledge_chunks`, `copilot_conversations` and `copilot_turns`. A partial unique index enforces the single active knowledge generation. Knowledge embeddings use normalized 384-dimensional arrays and native pgvector cosine distance where available. Shared knowledge is independent of user data. Conversations have an owner foreign key; turn records cascade with their conversation. A completed question and its answer share one transactional turn with an idempotent request ID and elapsed milliseconds. See [RAG architecture](rag-architecture.md).

## Relationships

```mermaid
erDiagram
    USERS ||--o{ STORE_ACCESS : holds
    STORES ||--o{ STORE_ACCESS : grants
    CATEGORIES o|--o{ CATEGORIES : groups
    CATEGORIES ||--o{ PRODUCTS : classifies
    STORES ||--o{ SALES_DAILY : records
    PRODUCTS ||--o{ SALES_DAILY : identifies
    STORES ||--o{ SNAPSHOTS : holds
    PRODUCTS ||--o{ SNAPSHOTS : measures
    MODEL_VERSIONS ||--o{ FORECAST_BATCHES : produces
    FORECAST_BATCHES ||--o{ FORECASTS : contains
    STORES ||--o{ FORECASTS : receives
    PRODUCTS ||--o{ FORECASTS : concerns
    USERS ||--o{ SCENARIOS : saves
    FORECASTS ||--o{ SCENARIOS : anchors
    SNAPSHOTS o|--o{ SCENARIOS : supplies
    SCENARIOS ||--o| RECOMMENDATIONS : yields
    RECOMMENDATIONS ||--o{ ALERTS : triggers
```

## Tables and keys

PK means primary key, FK means foreign key and UQ means unique. Identifiers in the ER diagram correspond to the table names below. All required columns are non-null unless marked optional. Use generated BIGINT surrogate IDs except where a composite PK is given.

| Table | Keys and principal columns | Constraints and intended reads |
| --- | --- | --- |
| users | `id` PK, `subject TEXT` UQ, `created_at TIMESTAMPTZ` | Store an opaque login subject. Index the unique subject for identity lookup. |
| stores | `id` PK, `source_store_id BIGINT` UQ, `city_code BIGINT`, `timezone TEXT` | Validate IANA timezone before insertion. Index city for dashboard filters. |
| store_access | `user_id` FK users, `store_id` FK stores, `role TEXT`, composite PK (user_id, store_id) | Allow reader/planner roles, unique grant per pair. Enforce scope on reads, exports and writes. |
| categories | `id` PK, optional `parent_id` FK categories, `level SMALLINT`, `source_code BIGINT` | Management group is the root. Enforce unique (parent, level, code), with a separate unique index for root codes. Validate immediate parent level and forbid cycles. |
| products | `id` PK, `source_product_id BIGINT` UQ, `category_id` FK categories | Category must reference a valid leaf at import. Index category for filtering. Version historical mappings with the analytical snapshot. |
| sales_daily | `store_id` FK stores, `product_id` FK products, `business_date DATE`, `revision TEXT`, composite PK on those four fields | `sales_24h` and `sales_window` DOUBLE PRECISION, optional if incomplete, `known_hours SMALLINT` and `stockout_hours SMALLINT` for the 16-hour window. Require nonnegative finite sales and 0 ≤ stockout ≤ known ≤ 16. |
| snapshots | `id` PK, `store_id` FK stores, `product_id` FK products, `as_of TIMESTAMPTZ`, `unit TEXT`, `usable NUMERIC`, `timely_incoming NUMERIC`, `source_ref TEXT` | Externally supplied, effective for a named `business_date DATE`. Quantities nonnegative. UQ (store, product, business_date, as_of, source_ref). Index by series and as_of descending. |
| model_versions | `id` PK, `version TEXT` UQ, `artifact_uri TEXT`, `sha256 CHAR(64)`, `feature_schema TEXT`, `train_cutoff TIMESTAMPTZ`, `run_ref TEXT` | Immutable bundle and reconstruction/calibration provenance. Validate checksum when loading a trusted artifact. |
| forecast_batches | `id` PK, `model_id` FK model_versions, `origin TIMESTAMPTZ`, `data_revision TEXT`, `status TEXT`, optional `published_at TIMESTAMPTZ` | UQ (model_id, origin, data_revision). Stage, validate and publish transactionally. Index published origins. |
| forecasts | `id` PK, `batch_id` FK forecast_batches, `store_id` FK stores, `product_id` FK products, `target_date DATE`, `unit TEXT` | UQ (batch_id, store_id, product_id, target_date). Store finite 0 ≤ P10 ≤ P50 ≤ P90 as DOUBLE PRECISION and a bounded `distribution JSONB` with support and probabilities summing to one. Index (store_id, product_id, target_date). |
| scenarios | `id` PK, `user_id` FK users, `forecast_id` FK forecasts, optional `snapshot_id` FK snapshots, `created_at TIMESTAMPTZ`, `inputs JSONB`, `request_key TEXT` | UQ (user_id, request_key) for retries. Freeze effective stock, receipts, unit, cost weights or service target, policy version and source in validated inputs. Changed assumptions get a new scenario. |
| recommendations | `id` PK, `scenario_id` UQ FK scenarios, `target NUMERIC`, `order_qty NUMERIC`, `shortage_probability DOUBLE PRECISION`, `expected_excess NUMERIC`, `created_at TIMESTAMPTZ` | Nonnegative finite quantities, probability in [0,1]. Restrict edits to preserve the saved result. Persist only complete calculations. |
| alerts | `id` PK, `recommendation_id` FK recommendations, `rule_version TEXT`, `state TEXT`, `created_at TIMESTAMPTZ` | Future feature. UQ (recommendation_id, rule_version) deduplicates events. Index (state, created_at) for pending alerts. |

Store instants as timezone-aware timestamps, serialize UTC, and retain the store-local business date separately. The batch origin and store timezone determine the next target date. A scheduler can group stores with compatible cutoffs. Future-known inputs carry an issue time in their source manifest. A historical snapshot must refer to the same store, item, scale and target date, and have been known by the decision time.

Enforce row-level and numeric checks at ingestion and in the database where expressible. Cross-table rules, distribution shape, deduplication and matching snapshot provenance require validation within the transaction. Reject mismatched units or reuse of an idempotency key with different inputs. Restrict deletion of referenced versions, forecasts and scenarios. Keep previous published batches addressable by ID. Readers select a single complete compatible vintage. Large model binaries and per-hour draws stay in versioned files. [System architecture](system-architecture.md)
