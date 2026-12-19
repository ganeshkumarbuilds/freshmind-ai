# Development roadmap

Phases 1–5 are complete when the verified [preprocessing report](../reports/preprocessing-report.md) is available. The [quality report](../reports/data-quality-report.md) documents the validated release. The [EDA report](../reports/exploratory-data-analysis.md) covers the first 42 training dates. Phases 6–18 remain planned, with phase 10 conditional.

| Phase and objective | Prerequisites | Deliverable | Test → completion criterion | Concepts to learn |
| --- | --- | --- | --- | --- |
| 1. Set up the environment | Windows workspace | Isolated Python package, lock, checks | Import, pytest, Ruff and pip checks → existing smoke suite passes. | Environments, editable installs, src layout |
| 2. Define requirements and architecture | 1 | Nine linked design documents | Review links, diagrams, cutoffs, assumptions and scope → Phase 3 has a bounded acquisition contract. | Requirements, architecture decisions, provenance |
| 3. Acquire and validate a bounded snapshot | 2, measured storage/RAM | Revision, license, checksums, schema, split-date manifest and sample of complete series | Re-read a partition, reconcile flags/counts and date keys → accepted sample or documented quarantine, with final labels reserved. | Parquet row groups, grain, data contracts |
| 4. Explore development history | 3 | Reproducible EDA of volumes, gaps, stocked windows and sparse groups | Reconcile plots to counts → eligible cohorts and denominator definitions documented. | Censoring, heterogeneity, seasonality |
| 5. Preprocess | 4 | Versioned daily/hourly tables, local quarantine, manifest, report and compact notebook | Duplicate, gap and malformed-array fixtures; training-only sample and bounded-prefix reconciliation → repeatable output and reason codes. | Validation, missingness, idempotency |
| 6. Engineer raw-history features | 5 | As-of lag/rolling/pooled feature builder | Perturb later dates → earlier features unchanged. | Time-aware joins, rolling windows |
| 7. Establish baselines | 6, frozen folds | Raw-sales forecasts and timings | Hand-check persistence, weekly naive and moving average → matched validation report. | Baselines, rolling origins |
| 8. Test advanced tabular models | 7 | CPU-bounded raw-history candidates and run manifests | Same folds and sample as baselines → recorded accuracy and resource trade-offs. | Regularization, tree ensembles, tracking |
| 9. Estimate hidden demand and refit | 5–8 | Three recovery methods, masked scores, rebuilt features, A/B/C forecasts and calibrated distributions | Hide complete stocked windows, audit totals and forward-fold fitting → matched pretest comparison and frozen calibration protocol. | Missing-not-at-random labels, ablation, quantile calibration |
| 10. Optionally test sequence models | 9, demonstrable validation gap and compute headroom | Small LSTM challenger or recorded skip rationale | Same inputs, folds and CPU budget → retain only with evidence from development dates. | Sequence modeling, opportunity cost |
| 11. Optimize one-period inventory | 9 plus decision from 10 | Newsvendor and simple policies, what-if risk and cost outputs | Boundary fixtures and common-demand simulation → versioned policy with unit and provenance checks. | Critical fractile, cycle service, fill rate |
| 12. Explain model and policy | 9, 11 | Forecast drivers, support flags and order breakdown | Recompute displayed arithmetic, inspect sampled explanations → outputs trace to inputs. | Model explanation, attribution limits |
| 13. Build backend and database | 11–12, schema review | FastAPI read/scenario endpoints, migrations and scoped storage | Transaction, rollback, authorization and replay checks → consistent published vintage and saved scenarios. | HTTP contracts, relational integrity |
| 14. Build the dashboard | 13 | Filtered views, scenario comparison and CSV | Exercise keyboard, empty states and export parity → MVP workflows pass. | Accessible interfaces, data visualization |
| 15. Add MLOps and monitoring | 9–14 | Automated checks, artifact promotion, drift/freshness reports and rollback | Simulate failed publication → last good batch remains available. | Model lineage, observability |
| 16. Test and optimize | 14–15 | Integration, latency, resource and regression report | Run acceptance suite and locked evaluation once → report paired scores, exclusions and measured budgets. | Profiling, error analysis, release gates |
| 17. Deploy | 16 | Versioned single-host release and runbook | Exercise health, backup/restore and rollback → reproducible recovery from a failed release. | Containers, operations |
| 18. Prepare portfolio documentation | 16–17 | Reproducible walkthrough, model/data cards, licensed examples and limitations | Replay documented workflow → every published metric links to a run and named target. | Scientific communication, evidence |

The ML architecture lists methodological stages. Implementation deliberately builds the raw-history path in phases 6–8 before adding reconstruction. Phase 9 reruns the same feature builder and forecasting comparisons with fold-local recovered history. Use validation for every iteration, including optional deep learning. Preserve the final block through policy selection and integration. [Evaluation strategy](evaluation-strategy.md)

## Phase 6 implementation

The raw-history feature pipeline and unlabeled next-day inference demonstration are available in the [feature engineering guide](feature-engineering.md). The [execution report](../reports/feature-engineering-report.md) records development-prefix support and artifact lineage.
