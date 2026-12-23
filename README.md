# FreshMind AI

Phase 6 publishes next-day predictors, separate labels and eligibility metadata from verified daily observations. [Feature engineering guide](docs/feature-engineering.md) · [Measured feature report](reports/feature-engineering-report.md)

**Intelligent Demand Forecasting and Inventory Optimization Platform for Perishable Retail**

Grocery retailers observe how many units sell while an item is available. After it sells out, shoppers may still want it, but the sales record cannot capture those purchases. A forecast based on sales alone can reinforce shortages. Ordering too much creates a different cost when unsold food spoils.

## Business objectives and proposed solution

- **Estimate unmet demand.** Use availability signals to identify stockout periods and estimate the demand hidden during those periods.
- **Forecast demand.** Compare forecasts against simple baselines using chronological evaluation that reflects how a retailer would use predictions.
- **Guide ordering.** Translate demand forecasts into suggested inventory quantities and evaluate the trade-off between waste and lost sales.

## Development status

Phases 1–7 cover the reproducible analysis environment, verified data acquisition, training-only exploration and preprocessing, as-of features, and leakage-controlled statistical baselines. Phase 8 is **COMPLETE WITH DOCUMENTED RESOURCE LIMITATIONS**. Its verified 50,000-series validation benchmark includes five full-population model/feature combinations and separately labeled training-subsample results. The accepted Group A+ HGB alternative uses deterministic complete-day subsampling within the frozen memory ceiling. The individual model-factory and orchestration coverage limitations are accepted; all aggregate coverage gates passed. [Consolidated Phase 8 report](reports/phase-8-final-report.md)

Phase 9 is **COMPLETE**, with causal hourly median reconstruction for 50.4 million selling hours, the full-population A/B/C Ridge comparison, and all required aggregate coverage gates passed. Experiment B was the provisional demand-aware candidate at Phase 9 closure, with 34.1280% WAPE on fully unflagged days versus 34.0437% for the observed-sales reference A. May 30 inference contains 150,000 unlabeled forecasts. Evaluation data remains sealed. [Reconstruction guide](docs/demand-reconstruction.md) · [Measured results](reports/demand-reconstruction-report.md) · [Phase 9 final report](reports/phase-9-final-report.md)

Phase 10 is **COMPLETE**. Full-population CPU LSTM experiments DL-A and DL-B were trained and evaluated across the frozen folds. Ridge A remains the observed-sales champion because DL-A fails the predefined bias tolerance despite its 34.5181% WAPE. DL-B is the new provisional demand-aware candidate, with 32.1576% unflagged proxy WAPE and a 5.7734% relative improvement over reconstructed Ridge B. Both final models were refit on 3.1 million eligible observations and generated 100,000 combined unlabeled forecasts for May 30. [Neural forecasting guide](docs/deep-learning-forecasting.md) · [Measured results](reports/deep-learning-report.md) · [Phase 10 final report](reports/phase-10-final-report.md)

Phase 11 is **COMPLETE**, with chronological May 30–June 5 uncertainty calibration, five matched inventory policies and 100,000 unlabeled June 6 forecast/recommendation records. Under the predefined 3:1 simulated shortage-to-surplus cost scenario, DL-B uncertainty-aware optimization has the lowest fully unflagged proxy cost, 9.7646% below Ridge A point replenishment. This is a simulation-based provisional inventory policy. All required aggregate coverage gates passed. [Phase 11 final report](reports/phase-11-final-report.md) · [Inventory guide](docs/inventory-optimization.md) · [Measured results](reports/inventory-optimization-report.md)

Phase 12 is **COMPLETE**, with 100,000 unlabeled June 6 explanation summaries, 50,000 exact Ridge local explanations and 500 representative detailed DL-B Integrated Gradients explanations. The typed offline interface retrieves detailed attributions on demand, verifies calibration provenance and reconciles feasible inventory recommendations. All 500 cached primary neural attributions passed the predefined completeness tolerance, and all aggregate quality gates passed. [Phase 12 final report](reports/phase-12-final-report.md) · [Explanation guide](docs/explainable-ai.md) · [Measured results](reports/explainability-report.md)

Phase 13 is **COMPLETE**, with the FastAPI backend, managed PostgreSQL schema, authenticated planner API, and verified local publication of 100,000 June 6 forecasts and associated summaries. The local PostgreSQL workflow, Neon TLS, migration and authentication smoke tests, and all required aggregate coverage gates passed. [Phase 13 final report](reports/phase-13-final-report.md) · [Backend API](docs/backend-api.md) · [Database integration](docs/database-integration.md)

Phase 14 is **COMPLETE, with documented whole-frontend unit coverage limitations**. The responsive React application serves verified backend data and implements the public, authenticated analytics, forecasting, inventory, explanation and saved-scenario workflow. Real local PostgreSQL browser verification, API/session coverage targets, typecheck, lint and production build passed. [Phase 14 final report](reports/phase-14-final-report.md) · [Frontend architecture](docs/frontend-architecture.md) · [User guide](docs/user-guide.md)

Phase 15 integrates an evidence-grounded Copilot, versioned knowledge retrieval, read-only analytical tools and MLOps verification. Local dense retrieval and the Neon pgvector capability have been verified. External generation requires a configured free provider, and container execution requires an available Docker Engine. [Copilot architecture](docs/rag-architecture.md) · [Copilot guide](docs/copilot-guide.md) · [MLOps](docs/mlops.md)

## Phase 4 exploration

Across 2.1 million store–product days from March 28 through May 8, 2024, stockout flags covered 11.48% of early selling hours and 33.64% of late selling hours. Positive sales appeared in 206,403 flagged hours. The timing of depletion within each hour remains unknown. [Executed notebook](notebooks/01_exploratory_data_analysis.ipynb) · [Analytical report](reports/exploratory-data-analysis.md) · [Business findings](reports/business-insights.md)

![Flagged selling hours by weekday](reports/figures/eda/10_hourly_stockouts.png)

```powershell
.\.venv\Scripts\python.exe scripts/run_eda.py --scope sample --no-figures
.\.venv\Scripts\python.exe scripts/run_eda.py --scope development --cutoff 2024-05-08 --batch-size 10000 --figures
.\.venv\Scripts\python.exe -m pytest -m real_data tests/integration/test_eda_pipeline.py
```

The measured training panel contains 4,500,000 rows across 50,000 store–product series. Evaluation is reserved for future chronological testing. [FreshRetailNet-50K on Hugging Face](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) · [Full data quality report](reports/data-quality-report.md)

## Phase 5 preprocessing

Preprocessing preserves observed normalized sales, records stable quality warnings, quarantines structurally invalid observations, and writes compact daily plus 16-hour selling-window Parquet outputs. The default cutoff remains 2024-05-08; no validation, calibration, or evaluation outcomes are opened. [Preprocessing policy and schema](docs/preprocessing.md) · [Measured run report](reports/preprocessing-report.md)

```powershell
.\.venv\Scripts\python.exe scripts\preprocess_data.py --scope sample --cutoff 2024-05-08 --batch-size 10000
.\.venv\Scripts\python.exe scripts\preprocess_data.py --scope development --cutoff 2024-05-08 --batch-size 10000
```

## Phase 7 statistical baselines

Four frozen raw-sales baselines are replayed one day at a time on May 9–29, 2024. The sample benchmark verifies 100 series, 2,100 targets, 8,400 predictions; full development verifies 50,000 series, 1,050,000 targets, and 4,200,000 predictions. Both artifacts are checksummed and independently reconciled. The development run proceeded only after the measured memory and disk gate passed. No evaluation file or later outcomes are used. [Frozen design and reproduction](docs/statistical-baselines.md) · [Measured evaluation report](reports/baseline-evaluation-report.md) · [Executed notebook](notebooks/04_statistical_forecasting_baselines.ipynb)

```powershell
.\.venv\Scripts\python.exe scripts\run_baselines.py --scope sample --batch-size 8192
.\.venv\Scripts\python.exe scripts\run_baselines.py --scope development --batch-size 8192
.\.venv\Scripts\python.exe scripts\report_baselines.py data\processed\baselines-v1\sample-dd7815cc2cfa-42af28941b1b-a53d9c61bde0-7afaee18f3a7-a82aa51aefb4 --development data\processed\baselines-v1\development-dd7815cc2cfa-42af28941b1b-6706832db892-18de3f9f9c39-fc58cc5ccf2c
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks\04_statistical_forecasting_baselines.ipynb --inplace --ExecutePreprocessor.timeout=300
```

## Phase 8 supervised forecasting

The selected champion is full-population Ridge Regression, Group A, alpha 10.0, with 35.4420% validation WAPE, 3.90% relative improvement over MA7, and 100% forecast coverage. The final local champion bundle is `data/processed/ml-full-population/development-causal-replay-v1-cf5bd6e68f94/fold-0-A-ridge/model.joblib`. Its verified metadata and fitted estimator establish 3,100,000 eligible observations from March 29 through May 29, 2024. Final inference covers all eight model/feature combinations and 400,000 unlabeled May 30 forecasts. The final bundle is under `fold-0-A-ridge`; the three numbered fold bundles are validation checkpoints.

The sample experiment compares the exact Phase 6 Group A and Group A+ predictor sets (configuration IDs A and B) across three chronological folds, with sample-only inner-window tuning. It forecasts observed fulfilled sales and produces unlabeled May 30 inference. The optimized sample artifact reproduced all validation predictions and selected hyperparameters. Production fitting uses supervised workers and model-specific memory projections, with separately identified deterministic training-day subsampling when needed. [Frozen policy and boundaries](docs/supervised-forecasting.md) · [Measured report](reports/supervised-forecasting-report.md) · [Executed notebook](notebooks/05_machine_learning_forecasting.ipynb)

```powershell
.\.venv\Scripts\python.exe scripts\train_ml_models.py --scope sample
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks\05_machine_learning_forecasting.ipynb --inplace --ExecutePreprocessor.timeout=300
```

## Reproduce Phase 3

From the project root, use the existing environment after installing the locked dependencies as described below.

```powershell
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/validate_data.py --batch-size 10000 --repeat-sample
.\.venv\Scripts\python.exe -m pytest -m real_data tests\integration\test_eda_pipeline.py tests\integration\test_preprocessing_real_data.py
```

The normal pytest command runs offline tests. Do not run every real-data integration test while later outcomes are reserved: the dataset split test opens `eval.parquet`, and the complete-sample membership test reads beyond the Phase 7 cutoff. Raw files, the compressed sample, and local JSON manifests stay under ignored data directories. [Acquisition guide](docs/dataset-acquisition.md)

## Documentation index

| Design document | Question it answers |
| --- | --- |
| [Problem statement](docs/problem-statement.md) | What can sales tell us when an item sells out? |
| [Product requirements](docs/product-requirements.md) | Who makes the decision, and how will each feature be accepted? |
| [System architecture](docs/system-architecture.md) | How do offline jobs, the API, storage and the dashboard communicate? |
| [Machine learning architecture](docs/ml-architecture.md) | How does an hourly stock signal inform tomorrow’s forecast and order quantity? |
| [Data dictionary](docs/data-dictionary.md) | Which fields exist, what do their values mean, and when are they available? |
| [Evaluation strategy](docs/evaluation-strategy.md) | How will the project test whether reconstruction helps? |
| [Statistical baselines](docs/statistical-baselines.md) | How are the raw-sales benchmarks replayed and compared without leakage? |
| [Supervised forecasting](docs/supervised-forecasting.md) | How does Phase 8 compare registered feature groups under chronological validation? |
| [Database design](docs/database-design.md) | Which records must be queryable, versioned and transactionally consistent? |
| [Development roadmap](docs/development-roadmap.md) | What evidence completes each phase? |
| [Architecture decisions](docs/architecture-decisions.md) | Which alternatives were considered, and what trade-offs follow? |

## Technology stack

| Stage | Tools |
| --- | --- |
| Phase 1 analysis environment | Python, NumPy, pandas, Matplotlib, seaborn, scikit-learn, JupyterLab, IPython kernel |
| Phase 1 quality and packaging | setuptools, pip, pytest, pytest-cov, Ruff, Git |
| Planned modeling | XGBoost, LightGBM, SHAP, and PyTorch if experiments justify it |
| Planned delivery and operations | FastAPI, PostgreSQL, React, TypeScript, Tailwind CSS, MLflow, Docker, GitHub Actions |

## Directory structure

```text
freshmind-ai/
├── .github/workflows/     Future automation
├── backend/               Future API
├── frontend/              Future retail interface
├── configs/               Project configuration files
├── data/
│   ├── raw/               Original source data
│   ├── interim/           Intermediate transformations
│   ├── processed/         Analysis-ready data
│   └── external/          Supporting data
├── docs/                  Project documentation
├── notebooks/             Exploratory analysis
├── reports/figures/       Generated charts
├── artifacts/
│   ├── models/            Trained model files
│   └── experiments/       Experiment outputs
├── scripts/               Project utilities
├── src/freshmind/
│   ├── __init__.py
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── forecasting/
│   ├── optimization/
│   ├── evaluation/
│   └── utils/
├── tests/
│   ├── unit/test_environment.py
│   └── integration/
├── .editorconfig
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements-dev.lock
└── README.md
```

Each Python package directory contains an `__init__.py` marker. Other empty leaf directories contain a `.gitkeep` so Git can preserve the layout.

## Local setup on Windows

Run PowerShell from the project root. The development lock targets Windows x64 and Python 3.11. Use an installed Python 3.11 executable to create the virtual environment. For the standard per-user installation the command is:

```powershell
$python311 = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'
& $python311 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.lock
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e ".[dev]"
```

If Python lives elsewhere, set `$python311` to its executable path. Editable installation makes imports resolve to `src/freshmind`, so source edits take effect immediately. The lock pins the resolved development environment, including transitive dependencies and the build backend.

Activate the environment in a PowerShell session that permits activation scripts:

```powershell
.\.venv\Scripts\Activate.ps1
python --version
deactivate
```

The setup and checks use the environment's interpreter directly and also work when activation scripts are restricted. In VS Code, select `.venv\Scripts\python.exe` as the Python interpreter and notebook kernel.

## Run the project checks

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import sys; print(sys.executable); assert sys.prefix != sys.base_prefix"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pip show freshmind-ai
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m pytest --cov --cov-report=term-missing
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
git status --short --branch
git check-ignore -v -- .venv/pyvenv.cfg data/raw/sample.csv artifacts/models/sample.bin
git ls-files --cached --others --exclude-standard -- .env.example data/raw/.gitkeep
```

The smoke tests check package discovery, installed metadata, library imports, and known results from small NumPy and pandas calculations. The coverage configuration measures branches and statements in the package once implementation begins.

## Configuration guide

| File | Purpose |
| --- | --- |
| `pyproject.toml` | Tells setuptools where to find the package and pip which libraries it needs. The `dev` extra adds notebook and quality tools. Ruff, pytest discovery, and coverage settings live here too. |
| `requirements-dev.lock` | Records exact package versions for repeating the tested Windows environment. |
| `.editorconfig` | Keeps indentation, encoding, and line endings consistent across editors. |
| `.gitignore` | Keeps machine-local files, secrets, datasets, and generated outputs out of source control while preserving the folder markers. |
| `.env.example` | Reserves a documented place for local settings. Phase 1 runs without credentials or a local environment file. |
