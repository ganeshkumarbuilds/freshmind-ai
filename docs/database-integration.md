# PostgreSQL integration

The application and Alembic both read `DATABASE_URL` from the root `.env`. Standard PostgreSQL URIs and Neon JDBC URLs with credentials in query parameters are normalized to the Psycopg SQLAlchemy dialect. Remote connections require TLS. Keep `.env` private and use a dedicated development branch for Neon. `JWT_SECRET_KEY` must contain at least 32 characters. Configure `APP_ENV`, `CORS_ALLOWED_ORIGINS`, `JWT_ACCESS_TOKEN_EXPIRE_MINUTES` and `ARTIFACT_ROOT` as needed.

For local development, use `docker compose -f backend/compose.yaml up -d` and supply the matching database settings in `.env`. An existing isolated native PostgreSQL instance is equally supported. Install the backend dependencies, then run from the project root:

```powershell
python -m alembic -c backend/alembic.ini upgrade head
python -m alembic -c backend/alembic.ini check
python -m scripts.publish_backend
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Publication verifies source manifests and lineage, checks row-level forecast and inventory parity, then writes the catalog, model versions, forecasts, recommendation and explanation summaries in batches within a PostgreSQL transaction. The active publication changes only after complete membership verification. An advisory transaction lock prevents concurrent publications. Identical verified publications are reusable. Source Parquet artifacts remain authoritative, with historical data served by bounded reads.

The schema has users, authenticated sessions, stores, hierarchical categories, products, series, publications, model versions, forecasts, recommendation summaries, explanation summaries, owner-scoped saved scenarios and audit events. Foreign keys and uniqueness constraints protect entity and forecast membership. A partial unique index enforces one active publication. Database sessions are bounded by a four-connection pool with two overflow connections and finite timeouts.

For Neon, verify connectivity and client TLS before migrating. Use the same configured database URL for runtime and migrations. Avoid destructive tests against remote databases; run them only against the disposable local database. See [Neon connection guidance](https://neon.com/docs/connect/choose-connection) and [secure connections](https://neon.com/docs/connect/connect-securely).
