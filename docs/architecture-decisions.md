# Architecture decisions

These decisions guide future implementation. The Python environment is in place. Each entry records the alternative considered and the consequence to verify.

| ID | Decision and reason | Alternative considered | Trade-off and follow-up |
| --- | --- | --- | --- |
| ADR-01 | Use Python for data, modeling and policy calculations so experiments and batch jobs share one implementation. | Separate R notebooks and a service implementation. | Shared code reduces translation errors. Profile memory and keep notebooks as thin clients. |
| ADR-02 | Use FastAPI and typed Pydantic contracts for future forecast reads and scenario requests. | Flask routes or a dashboard-only backend. | Schema validation and API documentation help the UI, but require explicit versioning and failure responses. |
| ADR-03 | Use PostgreSQL for published vintages, access grants and scenario transactions. | SQLite or a document store. | Relational constraints and concurrent reads justify an extra local service in the application phase. |
| ADR-04 | Use Parquet for wide history and hourly arrays so experiments can read bounded column subsets. | CSV or loading every row into PostgreSQL. | Requires an engine and partition discipline. Keep a revision manifest and measure decompressed size. |
| ADR-05 | Build a modular monolith with shared domain code and separate entry points. | Per-feature microservices. | A single developer can test and deploy it together. Keep module boundaries clear as workloads grow. |
| ADR-06 | Train offline and publish batch forecasts for online reads. | Fit or score the entire history during an API request. | Bounded serving latency costs freshness. Show forecast origin and handle missed batches explicitly. |
| ADR-07 | Establish naive and seasonal baselines before tuning ensembles. | Begin with boosted trees or neural networks. | Baselines expose calendar and alignment errors cheaply. Keep their scores on identical cohorts. |
| ADR-08 | Split all series on common chronological origins and reserve a final block. | Randomly split rows. | Fewer independent periods are available. Report origin-level variability and the test cutoff. |
| ADR-09 | Compare raw history with fold-local stockout reconstruction. | Treat recorded sales as unconstrained demand or drop all flagged days. | Recovery can add bias under demand spikes. Keep observed series, backoff flags and masked-hour evaluations. |
| ADR-10 | Make deep learning conditional on a validation gap and measured compute headroom. | Require an LSTM in the MVP. | Sequence structure may help, but short histories and tuning cost can erase gains. A documented skip completes the decision. |
| ADR-11 | Develop CPU-first using whole-series samples and bounded partitions. | Assume GPU acceleration or full-panel in-memory training. | Faster iteration trades population coverage for tractability. Log sample membership and stratify results. |
| ADR-12 | Track every experiment from the first baseline using manifests, adding MLflow when needed. | Depend on notebook output or introduce hosted MLOps immediately. | Requires disciplined run metadata but keeps comparisons reproducible offline. |
| ADR-13 | Label recommendations, costs, unmet demand and excess as simulated when based on assumptions. | Interpret leftovers as actual waste or cost differences as realized savings. | Preserves a defensible claim. Physical deployment needs unit conversion, costs, stock, fulfillment and disposal records. |

Revisit a decision when its consequence is measured, such as a batch exceeding RAM, an API missing its target, or a model failing to improve over seasonal naive. Record the evidence and the superseding decision alongside the original. [Roadmap](development-roadmap.md)
