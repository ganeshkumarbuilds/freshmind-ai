# FreshMind AI

**Demand Forecasting and Inventory Optimization for Perishable Retail**

FreshMind AI is an end-to-end machine-learning and analytics platform designed to help grocery retailers make better replenishment decisions for perishable products. It addresses a key limitation of sales-based forecasting: when an item is out of stock, recorded sales can understate actual customer demand.

The project combines stockout-aware demand analysis, chronological forecasting experiments, uncertainty calibration, inventory policy simulation, explainable predictions, and a full-stack planning interface.

> **Project status:** Phases 1–14 are complete, with documented scope and coverage limitations. Phase 15 integrates the evidence-grounded Copilot and MLOps verification workflows. The project is an actively developed research and engineering platform; experimental and proxy results are identified as such throughout this README.

---

## Table of contents

- [The problem](#the-problem)
- [Solution and objectives](#solution-and-objectives)
- [Key capabilities](#key-capabilities)
- [Dataset and exploratory findings](#dataset-and-exploratory-findings)
- [Forecasting and inventory results](#forecasting-and-inventory-results)
- [System architecture](#system-architecture)
- [Technology stack](#technology-stack)
- [Development status](#development-status)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Quality checks](#quality-checks)
- [Documentation](#documentation)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Future work](#future-work)

---

## The problem

Perishable retailers face two competing operational risks:

- **Stockouts:** recorded sales stop reflecting customer demand when products become unavailable.
- **Overstocking:** excess inventory can expire or spoil, increasing waste and operating costs.

A forecasting model trained only on fulfilled sales may interpret stockout-constrained sales as genuinely low demand. This can reinforce under-ordering. On the other hand, simply increasing replenishment can create avoidable waste.

FreshMind AI investigates how availability signals and stockout-aware demand reconstruction can improve forecasts and support more balanced inventory decisions.

## Solution and objectives

FreshMind AI develops a reproducible workflow that connects historical retail data to demand forecasts and inventory recommendations.

1. **Understand availability and sales.** Explore store–product sales patterns and identify periods affected by stockouts.
2. **Estimate demand hidden by stockouts.** Reconstruct hourly demand signals using causal, availability-aware methods.
3. **Forecast future demand.** Compare statistical and machine-learning approaches using chronological validation.
4. **Quantify uncertainty.** Calibrate forecast uncertainty using time-ordered data.
5. **Support replenishment decisions.** Compare inventory policies under an explicitly defined shortage-to-surplus cost scenario.
6. **Explain model outputs.** Provide global summaries and local feature-attribution explanations.
7. **Deliver planning workflows.** Publish forecasts and explanations through an authenticated API and a React application, with an evidence-grounded Copilot for analytical assistance.

---

## Key capabilities

### 1. Stockout-aware demand analysis

- Examines hourly availability and sales signals.
- Separates observed fulfilled sales from reconstructed demand signals.
- Uses causal reconstruction so future observations are not used to build earlier predictors.
- Keeps data-quality warnings and eligibility metadata alongside derived features.

### 2. Chronological demand forecasting

- Establishes statistical baselines before evaluating more complex models.
- Compares registered feature groups under frozen chronological validation folds.
- Includes Ridge Regression, histogram-based gradient boosting alternatives, and CPU LSTM experiments.
- Tracks forecast coverage and bias alongside WAPE.
- Keeps validation, calibration, and evaluation data boundaries explicit.

### 3. Uncertainty-aware inventory optimization

- Calibrates forecast uncertainty using chronological data.
- Compares multiple replenishment policies under a predefined cost scenario.
- Produces forecast and recommendation records for downstream planning.
- Labels simulated cost outcomes as proxy results rather than observed retail savings.

### 4. Explainable forecasting

- Produces explanation summaries for forecast records.
- Supports exact local Ridge explanations and representative DL-B Integrated Gradients explanations.
- Checks attribution completeness against a predefined tolerance.
- Retrieves detailed explanations on demand through a typed offline interface.

### 5. Full-stack planning application

- FastAPI backend with authenticated planner endpoints.
- Managed PostgreSQL schema and migration workflow.
- React application for analytics, forecasts, inventory recommendations, explanations, and saved scenarios.
- Responsive public and authenticated application workflows.

### 6. Evidence-grounded AI Copilot

- Integrates versioned knowledge retrieval.
- Provides read-only analytical tools.
- Grounds responses in project knowledge and analytical context.
- Supports local dense retrieval; external text generation requires a configured provider.
- Copilot capabilities and external-provider availability depend on runtime configuration.

---

## Dataset and exploratory findings

The project uses the [FreshRetailNet-50K dataset](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K).

The measured training panel contains:

| Dataset characteristic | Reported value |
|---|---:|
| Store–product series | 50,000 |
| Training-panel rows | 4,500,000 |
| Exploratory store–product days | 2.1 million |
| Exploratory period | March 28–May 8, 2024 |

### Stockout exposure

During the exploratory period, stockout flags covered:

- **11.48%** of early selling hours (06:00–14:00).
- **33.64%** of late selling hours (14:00–22:00).

Positive sales were also observed in 206,403 flagged hours. The exact timing of depletion within each hour is unknown, so these observations require careful interpretation.

These findings motivate the project's stockout-aware demand reconstruction work. They do not, by themselves, establish the amount of unmet demand.

Further detail: [Exploratory data analysis](reports/exploratory-data-analysis.md) · [Business insights](reports/business-insights.md) · [Data quality report](reports/data-quality-report.md).

---

## Forecasting and inventory results

The following figures are reproduced from the project's phase reports. They describe specific validation or proxy experiments and should not be interpreted as guaranteed real-world performance.

| Experiment | Reported result | Interpretation |
|---|---:|---|
| Phase 8 Ridge Regression champion | 35.4420% validation WAPE | Group A, alpha 10.0; 3.90% relative improvement over the MA7 baseline and 100% forecast coverage. |
| Phase 10 DL-B | 32.1576% unflagged proxy WAPE | Provisional demand-aware candidate; 5.7734% relative improvement over reconstructed Ridge B. |
| Phase 11 DL-B uncertainty-aware policy | 9.7646% lower fully unflagged proxy cost | Compared with Ridge A point replenishment under the predefined 3:1 simulated shortage-to-surplus cost scenario. |

### How to interpret these results

- Ridge A remained the observed-sales champion at Phase 10 because DL-A did not meet the predefined bias tolerance, despite its reported 34.5181% WAPE.
- DL-B became the provisional demand-aware candidate based on the reported unflagged proxy WAPE.
- The inventory result is based on a simulation and a specified cost ratio. It is not a measured reduction in a retailer's actual waste or lost-sales costs.
- Evaluation data remains sealed according to the documented experiment boundaries. The figures above are phase-specific results, not final held-out evaluation claims.

Detailed methodology and reproduction steps are available in the [Phase 8 report](reports/phase-8-final-report.md), [Phase 10 report](reports/phase-10-final-report.md), and [Phase 11 report](reports/phase-11-final-report.md).

---

## System architecture

FreshMind AI is organized around an offline data and ML workflow, a backend service, persistent storage, and a web application.

```text
                 Retail dataset and source observations
                                |
                                v
                 Data validation and preprocessing
                                |
                                v
              Stockout-aware features and reconstruction
                                |
                                v
            Statistical and machine-learning experiments
                                |
                                v
            Forecasting and uncertainty calibration
                                |
                                v
                 Inventory policy optimization
                                |
                                v
                 Explanations and forecast records
                                |
                                v
             FastAPI backend <----> PostgreSQL
                                |
                                v
                    React planning application
                                |
                                v
                Evidence-grounded AI Copilot
```

### Main components

| Component | Responsibility |
|---|---|
| Data and preprocessing pipeline | Acquisition, validation, exploratory analysis, preprocessing, and feature generation |
| Forecasting pipeline | Statistical baselines, supervised models, neural forecasting, and chronological validation |
| Inventory optimization | Uncertainty calibration and replenishment-policy comparison |
| Explainability | Explanation summaries and local feature attributions |
| FastAPI backend | Authenticated planner APIs and application services |
| PostgreSQL | Persistent application and planning data |
| React frontend | Analytics, forecasts, inventory, explanations, and saved-scenario workflows |
| Copilot and retrieval | Versioned knowledge retrieval and read-only analytical assistance |

For detailed design decisions, see [System architecture](docs/system-architecture.md), [ML architecture](docs/ml-architecture.md), and [Backend API](docs/backend-api.md).

---

## Technology stack

| Area | Technologies |
|---|---|
| Language and data analysis | Python, NumPy, pandas |
| Machine learning | scikit-learn, Ridge Regression, histogram-based gradient boosting, TensorFlow/PyTorch-based experiments as documented in phase reports |
| Deep learning | CPU LSTM experiments |
| Data science and visualization | JupyterLab, Matplotlib, seaborn |
| Backend | FastAPI |
| Database and migrations | PostgreSQL, SQLAlchemy, Alembic |
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| AI assistance | Retrieval-augmented generation, dense retrieval, configured external generation provider |
| Testing and code quality | pytest, pytest-cov, Ruff |
| Development and delivery | Git, GitHub Actions configuration, Docker-dependent workflows where available |
| Deployment configuration | Vercel and Render-related project configuration |

The exact installed versions are defined by the project dependency and lock files. Optional integrations may require additional local or hosted services.

---

## Development status

The project is organized into documented development phases. The status below summarizes the current README's phase records.

| Phase | Scope | Status |
|---|---|---|
| 1–7 | Reproducible environment, data acquisition, exploration, preprocessing, as-of features, and statistical baselines | Complete |
| 8 | Supervised forecasting and full-population validation benchmark | Complete with documented resource and coverage limitations |
| 9 | Causal hourly demand reconstruction and Ridge comparisons | Complete |
| 10 | Full-population CPU LSTM experiments | Complete |
| 11 | Uncertainty calibration and inventory policy comparison | Complete |
| 12 | Forecast explanations and attribution validation | Complete |
| 13 | FastAPI backend, PostgreSQL schema, authenticated planner API, and local publication | Complete |
| 14 | React planning application and local PostgreSQL browser verification | Complete with documented whole-frontend unit coverage limitations |
| 15 | Evidence-grounded Copilot, versioned retrieval, read-only analytical tools, and MLOps verification | Integrated; external generation and container workflows depend on configuration and available services |

See the [development roadmap](docs/development-roadmap.md) and the consolidated phase reports for scope, evidence, and accepted limitations.

---

## Repository structure

```text
freshmind-ai/
├── .github/
│   └── workflows/          # CI and automation configuration
├── backend/                # FastAPI application and backend tests
├── frontend/               # React application
├── configs/                # Project configuration
├── data/
│   ├── raw/                # Original source data (local/ignored)
│   ├── interim/            # Intermediate transformations
│   ├── processed/          # Analysis-ready data and experiment outputs
│   └── external/           # Supporting data
├── docs/                   # Architecture, methodology, and user guides
├── notebooks/              # Executed analysis and experiment notebooks
├── reports/
│   └── figures/            # Generated charts
├── artifacts/
│   ├── models/             # Model artifacts
│   └── experiments/        # Experiment outputs
├── scripts/                # Data, training, and reporting utilities
├── src/
│   └── freshmind/          # Python package
│       ├── data/
│       ├── features/
│       ├── models/
│       ├── forecasting/
│       ├── optimization/
│       ├── evaluation/
│       └── utils/
├── tests/
│   ├── unit/
│   └── integration/
├── .env.example
├── pyproject.toml
├── requirements-dev.lock
└── README.md
```

Generated datasets, local credentials, and machine-specific artifacts should remain outside version control as configured by `.gitignore`.

---

## Getting started

### Prerequisites

- Windows x64 (the documented development lock targets this environment).
- Python 3.11.
- Node.js and npm for frontend development.
- PostgreSQL for database-backed application workflows.
- Git.
- Optional services and credentials for configured external AI generation or container workflows.

### 1. Clone the repository

```powershell
git clone https://github.com/ganeshkumarbuilds/freshmind-ai.git
cd freshmind-ai
```

### 2. Create the Python environment

The documented development lock targets Windows x64 and Python 3.11.

```powershell
$python311 = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'
& $python311 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.lock
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e ".[dev]"
```

If Python 3.11 is installed in a different location, update `$python311` to point to that executable.

### 3. Configure environment variables and services

Review `.env.example` and the relevant setup guides before configuring the backend. Database-backed workflows require a PostgreSQL connection and the project's migration setup. Do not commit `.env` files, credentials, or private database URLs.

- [Database integration](docs/database-integration.md)
- [Backend API](docs/backend-api.md)
- [Copilot guide](docs/copilot-guide.md)

### 4. Install frontend dependencies

```powershell
cd frontend
npm install
```

Use the scripts defined in `frontend/package.json` to run the development server and build the frontend. Return to the repository root when running Python project commands.

> **Note:** The repository contains multiple workflows (offline experiments, API, database, frontend, and Copilot). Follow the relevant guide for the component you want to run; installing the Python development environment alone does not start the complete application.

---

## Reproducing the experiments

The project provides scripts and notebooks for reproducible data and modeling workflows. The commands below are documented examples from the repository and should be run from the project root using the project virtual environment.

### Exploratory data analysis

```powershell
.\.venv\Scripts\python.exe scripts\run_eda.py --scope sample --no-figures
.\.venv\Scripts\python.exe scripts\run_eda.py --scope development --cutoff 2024-05-08 --batch-size 10000 --figures
.\.venv\Scripts\python.exe -m pytest -m real_data tests\integration\test_eda_pipeline.py
```

### Data acquisition and validation

```powershell
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\validate_data.py --batch-size 10000 --repeat-sample
.\.venv\Scripts\python.exe -m pytest -m real_data tests\integration\test_eda_pipeline.py tests\integration\test_preprocessing_real_data.py
```

### Preprocessing

```powershell
.\.venv\Scripts\python.exe scripts\preprocess_data.py --scope sample --cutoff 2024-05-08 --batch-size 10000
.\.venv\Scripts\python.exe scripts\preprocess_data.py --scope development --cutoff 2024-05-08 --batch-size 10000
```

### Statistical baselines

```powershell
.\.venv\Scripts\python.exe scripts\run_baselines.py --scope sample --batch-size 8192
.\.venv\Scripts\python.exe scripts\run_baselines.py --scope development --batch-size 8192
```

### Supervised forecasting

```powershell
.\.venv\Scripts\python.exe scripts\train_ml_models.py --scope sample
```

The notebooks and phase reports provide the complete experiment context, including frozen boundaries, artifact identifiers, and measured results.

> **Data-boundary warning:** The normal pytest command runs offline tests. Do not run every real-data integration test without first reviewing the documented data-split restrictions. Some tests intentionally access evaluation or post-cutoff data, which remains reserved by the experiment protocol.

---

## Quality checks

Run the following checks from the repository root:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m pytest --cov --cov-report=term-missing
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
git diff --check
git status --short --branch
```

The project's phase reports document additional API, database, browser, frontend, and integration checks. Review those reports for the exact scope of each verification and any accepted coverage limitations.

---

## Documentation

The repository includes detailed documentation for methodology, architecture, reproducibility, and application workflows.

| Document | Description |
|---|---|
| [Problem statement](docs/problem-statement.md) | Business problem and stockout-related demand limitations |
| [Product requirements](docs/product-requirements.md) | User workflows and feature acceptance criteria |
| [System architecture](docs/system-architecture.md) | Data jobs, API, storage, and dashboard architecture |
| [ML architecture](docs/ml-architecture.md) | Forecasting and inventory workflow |
| [Data dictionary](docs/data-dictionary.md) | Dataset fields, meanings, and availability |
| [Evaluation strategy](docs/evaluation-strategy.md) | Evaluation design and data boundaries |
| [Demand reconstruction](docs/demand-reconstruction.md) | Causal hourly demand reconstruction |
| [Supervised forecasting](docs/supervised-forecasting.md) | Feature groups and chronological model validation |
| [Deep-learning forecasting](docs/deep-learning-forecasting.md) | LSTM experiment design |
| [Inventory optimization](docs/inventory-optimization.md) | Uncertainty calibration and replenishment policies |
| [Explainable AI](docs/explainable-ai.md) | Explanation summaries and feature attributions |
| [Backend API](docs/backend-api.md) | Backend endpoints and planner API |
| [Database integration](docs/database-integration.md) | PostgreSQL setup and integration |
| [Frontend architecture](docs/frontend-architecture.md) | React application structure |
| [User guide](docs/user-guide.md) | Application workflows |
| [Copilot architecture](docs/rag-architecture.md) | Retrieval and Copilot design |
| [Copilot guide](docs/copilot-guide.md) | Copilot configuration and usage |
| [MLOps](docs/mlops.md) | Model and operational verification |
| [Development roadmap](docs/development-roadmap.md) | Phase progression and completion evidence |
| [Architecture decisions](docs/architecture-decisions.md) | Alternatives and engineering trade-offs |

---

## Limitations and responsible use

FreshMind AI is a research and engineering project. Its results should be interpreted within the documented datasets, experiment boundaries, and simulation assumptions.

- Reconstructed demand is an estimate; the exact time of stock depletion within an hour is not known.
- Forecast metrics depend on the validation design, target definition, and eligible observations.
- Proxy WAPE on unflagged days is not equivalent to final performance on an untouched real-world deployment.
- Inventory cost comparisons depend on the simulated shortage-to-surplus cost ratio and policy assumptions.
- External evaluation outcomes remain sealed under the documented experiment protocol.
- Resource constraints affected some model and coverage workflows; consult the relevant phase reports for accepted limitations.
- Copilot external generation depends on a configured provider. Container-based workflows require an available Docker Engine.
- Local verification does not by itself establish production readiness, operational reliability, or business impact.

The system is intended to support analysis and planning, not to replace retailer judgment or operational validation.

---

## Future work

Potential next steps include:

- Complete broader production-like hosting and operational verification.
- Expand model and frontend test coverage where documented limitations remain.
- Validate forecasts and inventory policies against additional held-out periods and representative retail operations.
- Evaluate demand reconstruction under additional stockout patterns and store conditions.
- Improve monitoring, structured logging, and operational observability.
- Extend Copilot provider configuration and verify deployed retrieval and generation workflows.
- Gather feedback from retail planners to refine recommendation workflows.

---

## Author

**Ganesh Kumar**

- GitHub: [@ganeshkumarbuilds](https://github.com/ganeshkumarbuilds)
- Repository: [FreshMind AI](https://github.com/ganeshkumarbuilds/freshmind-ai)

---

*FreshMind AI explores how stockout-aware demand estimation, forecasting, explainability, and inventory optimization can work together in a practical retail planning platform.*
