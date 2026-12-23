# System architecture

Use one modular application with two entry points. A scheduled Python process trains or scores offline. A FastAPI process reads published results and evaluates lightweight scenarios on demand. Both import the same feature contracts and inventory rule from `src/freshmind`. The UI never triggers training.

## High-level system

```mermaid
flowchart LR
    Planner[Planner] --> UI[React dashboard]
    UI -->|HTTPS JSON| API[FastAPI application]
    API --> DB[(PostgreSQL)]
    API --> Rule[Inventory policy]
    Job[Offline Python jobs] --> Core[Features and models]
    Job --> Rule
    Core --> Files[(Parquet and model artifacts)]
    Job -->|Publish complete batch| DB
```

| Component | Responsibility and delivery stage |
| --- | --- |
| Analytical package | MVP. pandas/NumPy for bounded transforms, scikit-learn for baselines, quantiles and calibration. Introduce a Parquet engine at acquisition. Use LightGBM or XGBoost only if experiments justify the cost. PyTorch stays optional. |
| Offline entry point | MVP. Validate snapshot, fit fold-local transforms, compare runs, load a promoted artifact for scheduled batch scoring. Keep a manifest with model, feature schema, dataset revision, environment and checksums. |
| API and persistence | Application MVP. FastAPI and Pydantic validate IDs, dates, units and payload limits. SQLAlchemy handles queries and transactions. Alembic versions PostgreSQL schema changes. Read precomputed quantiles and a bounded distribution representation for risk queries. |
| UI and export | Application MVP. React, TypeScript, Tailwind CSS and Recharts support filtering and accessible chart/table pairs. CSV export uses the same authorized query and selection. |
| Operations | Start with local manifests and structured logs. Add MLflow when comparative experiments accumulate, GitHub Actions for repeatable CI, and Docker for deployment. Add SHAP only for a promoted model and a bounded explanation sample. |

## End-to-end data flow

```mermaid
flowchart LR
    Source[Versioned release] --> Raw[Immutable raw Parquet]
    Raw --> Gate{Schema and quality pass}
    Gate -->|No| Quarantine[Quarantine and report]
    Gate -->|Yes| History[Validated history]
    History --> Features[As-of feature partitions]
    Features --> Batch[Next-day batch inference]
    Model[Promoted artifact] --> Batch
    Batch --> Stage[Validate staged results]
    Stage --> Publish[Publish forecast batch]
    Publish --> Report[Dashboard and export]
```

Keep large arrays and intermediate labels on disk. Carry store, product, business date, scale, data revision and issue time through joins. Publish a small aggregate read model and selected forecasts to PostgreSQL. [Data ownership and keys](database-design.md)

## ML training pipeline

```mermaid
flowchart TD
    Dates[Freeze chronological folds] --> Hist[Earlier training history]
    Hist --> Raw[Raw sales baseline]
    Hist --> Recovery[Fit reconstruction on earlier stocked hours]
    Recovery --> Rebuild[Rebuild causal histories]
    Rebuild --> Train[Train matched B and C models]
    Raw --> Compare[Score common validation targets]
    Train --> Compare
    Compare --> Calibrate[Select and calibrate on pretest dates]
    Calibrate --> Test[Locked final evaluation]
    Test --> Review[Record results and promotion decision]
```

Support separate fit, score and publish commands later. A model version identifies preprocessing, reconstruction, quantile calibration, schema and training cutoff as well as model weights. Keep the selected baseline when a candidate fails the predeclared quality or resource criteria. [Experimental design](evaluation-strategy.md)

## Prediction request sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Dashboard
    participant API as FastAPI
    participant DB as PostgreSQL
    User->>UI: Select item and forecast date
    UI->>API: Request forecast for store and origin
    API->>API: Authorize store and validate inputs
    API->>DB: Read matching published vintage
    alt Forecast available
        DB-->>API: Quantiles and provenance
        API-->>UI: Forecast with timestamp and scale
    else No matching forecast
        DB-->>API: Empty result
        API-->>UI: Unavailable for requested date
    end
    UI-->>User: Show result or unavailable state
```

Unknown IDs or missing results return 404, invalid requests 422, and transient database outages 503. A stale vintage may be displayed only with its true date and a stale label. Retry transient reads with a bounded backoff. Return a request ID and log diagnostic detail server-side.

## Inventory recommendation workflow

```mermaid
flowchart TD
    Forecast[Published demand distribution] --> Check{Compatible scenario inputs}
    Input[Stock receipts costs or service target] --> Check
    Check -->|Missing or invalid| Stop[Show missing inputs]
    Check -->|Valid| Quantile[Select policy quantile]
    Quantile --> Order[Subtract usable stock and timely receipts]
    Order --> Risk[Floor order at zero and score risk]
    Risk --> Save[Save scenario and recommendation]
    Save --> Show[Show simulated result and assumptions]
```

The API can run a what-if using a published distribution without refitting the model. Reject an unsupported quantile if the stored grid cannot provide the requested target under the declared interpolation policy. Persist inputs and result together.

## Planned deployment

```mermaid
flowchart LR
    Browser[Browser] --> Web[Static frontend and HTTPS proxy]
    Web --> App[Application container]
    App --> DB[(Private PostgreSQL volume)]
    Schedule[Local scheduler] --> Job[Batch process using application image]
    Job --> DB
    Job --> Volume[Versioned Parquet and artifact volume]
    CI[GitHub Actions checks] --> Image[Versioned build image]
    Image --> App
    Image --> Job
```

Local development can run each entry point natively. The later single-host deployment keeps PostgreSQL private, limits API workers, and backs up application data plus manifests. Record run ID, cutoff, rows accepted/rejected, peak memory, duration, artifact checksum and exception category. Exclude secrets and raw request bodies. Stage files under a new run ID, verify checksums/counts, then atomically publish a manifest or switch the active batch in a transaction. Replays use the same logical keys. Roll back the pointer to the last compatible artifact and rerun missed partitions.

The reference machine has four physical cores and previously had about 3 GB RAM and 20 GB disk free. Recheck headroom before each large run. Project only needed columns, start with a reproducible subset of whole series, read one row group/partition at a time, and expand hourly arrays for that chunk only. Run one training job at a time, start with one or two threads and measure actual peak memory and temporary disk use before scaling. Stop before paging or filling the disk. Prefer compact daily tables for API reads. These budgets are design inputs, pending measurement.

Phase 11 publishes a versioned, checksum-verified calibrated recommendation artifact and a typed `PlannerRequest`/`PlannerResponse` interface with serializable scenario inputs. A future application can verify the artifact once per compatible version and evaluate custom order constraints through the independent optimization package. The default reference scenario is simulated. No database, HTTP or frontend implementation was introduced. See [inventory optimization](inventory-optimization.md).

Phase 12 publishes dashboard-ready summary records, exact Ridge feature contributions, representative neural temporal attributions and a typed `ExplanationRequest`/`ExplanationResponse` JSON interface. Detailed neural explanations for an arbitrary frozen series reuse its verified compact input cache and saved weights on demand. Scenario counterfactuals reuse the optimizer with unchanged calibrated demand. See [explainable AI](explainable-ai.md).

## Phase 13 serving implementation

The implemented entry point is `backend.app.main:app`. SQLAlchemy and Alembic manage PostgreSQL persistence, with a transactional publication of verified forecast, recommendation and explanation rows. The analytical service reads bounded historical Parquet partitions and delegates inventory and explanation computations to the existing scientific modules. A single explanation worker, bounded cache and available-memory preflight constrain uncached neural attribution. The future React client can use the typed OpenAPI schema and a short-lived bearer token held in browser memory. The future RAG service can call authenticated, bounded APIs using publication, forecast and scenario identifiers as provenance. Scenario access must preserve caller ownership, and retrieval must retain date and model-version metadata. See [backend API](backend-api.md) and [database integration](database-integration.md).

## Phase 15 Copilot and operations

The authenticated Copilot combines explicit versioned Markdown evidence, sparse PostgreSQL search, normalized CPU embeddings and typed read-only analytical service operations. PostgreSQL persists shared corpus generations and owner-scoped conversation turns. The provider boundary is limited to configured free generation for shared knowledge questions, with citation ID validation and transparent local evidence fallback. Natural-language numerical requests use the existing planner and forecasting services. The frontend workspace renders cited evidence and structured values without unsafe HTML. Release verification, aggregate operational counters, historical drift scripts, Docker packaging and CI workflows extend the existing system. See [RAG architecture](rag-architecture.md) and [MLOps](mlops.md).

## Phase 14 frontend implementation

React and Vite implement the public pages, guarded workspace, historical demand analytics, bounded forecast explorer, inventory planner, attribution interface, saved scenarios, model performance and account settings. TanStack Query handles read caches and scenario invalidation; an in-memory bearer token and backend session records enforce the authenticated workflow. Analytical and planning routes load dynamically, and the backend remains authoritative for calculations. The local development proxy forwards `/api` to the normal FastAPI entry point using the isolated local PostgreSQL publication. Future RAG can use the authenticated application shell and centralized typed API boundary. See [frontend architecture](frontend-architecture.md) and [user guide](user-guide.md).
