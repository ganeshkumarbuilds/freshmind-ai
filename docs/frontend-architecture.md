# Frontend architecture

Phase 14 uses React, Vite, TypeScript, Tailwind CSS, React Router, TanStack Query, Recharts and Lucide. The application serves historical June 6, 2024 forecasts from the verified local PostgreSQL publication. The original Neon configuration remains private and unchanged.

## Application structure

- `frontend/src/main.tsx` defines public and guarded workspace routes, navigation and lazy-loaded analytical and planning pages.
- `api.ts` owns typed API contracts, URL parameters, request cancellation, timeouts, authorization and structured errors. `/api/v1` requests go through the Vite development proxy. An API origin can be supplied using the public `VITE_API_BASE_URL` variable.
- `auth.tsx` maintains user identity and token expiry in React context. The token stays in memory and is cleared on logout, expiry or authenticated 401. Reloading requires signing in again. The application uses the backend session revocation contract.
- `public.tsx` implements the homepage and registration/login. `analytics.tsx` contains overview, historical demand, forecast discovery and model performance. `planning.tsx` contains scenario calculation, saved scenarios and attribution.
- `components.tsx` and `charts.tsx` share accessible controls, tables, pagination, state indicators and responsive charts. CSS uses forest green, sage, warm neutral and white. The original generated produce photograph is compressed to a local WebP image.

TanStack Query handles bounded read requests and cache invalidation after scenario writes. Private cache is removed on logout. Expensive neural detail is loaded on explicit request after an existing summary request finishes. The frontend uses backend calculations and applies display formatting and descriptive aggregation. Forecast and scenario data retain provenance, normalized units and historical date scope.

## Local development

From the repository root, start the previously verified isolated native PostgreSQL cluster if needed. Its data directory is `data/processed/backend-local/pgdata`. The PostgreSQL 18 `pg_ctl` executable can be invoked with `-D <absolute data directory> -l <local log> start`. For a fresh local database, follow [database integration](database-integration.md) for Docker Compose, migrations and publication.

In one PowerShell terminal at the repository root:

```powershell
.\.venv\Scripts\python.exe frontend/scripts/start_local_backend.py
```

This reads the ignored local `.env.test` configuration and checks the isolated loopback port 55432. It overrides the root database URL only for the launched API process and generates an ephemeral signing key. The root `.env` remains intact. The backend uses `backend.app.main:app` at `http://127.0.0.1:8000`.

In a second terminal:

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Open `http://127.0.0.1:5173`. Use `npm.cmd` on Windows when PowerShell blocks `npm.ps1`. Swagger is at `http://127.0.0.1:8000/docs`. No browser environment variable contains database credentials or signing keys.

## Verification

From `frontend`, run `npm.cmd run typecheck`, `npm.cmd run lint`, `npm.cmd run test -- --coverage`, and `npm.cmd run build`. With both local servers running, `npm.cmd run e2e` executes a genuine browser workflow in installed Chrome against the verified publication. It captures screenshots under `reports/phase14-screenshots` and checks responsive viewport dimensions, console errors and network failures. The test creates synthetic `phase14-<UUID>@example.com` users and deletes the scenario. Remove the synthetic users and associated audit records from the isolated database after verification. Use the disposable local database for tests.

## Future extension

The application shell provides an authenticated route boundary and a central API client for future RAG functionality. A future Copilot route can consume bounded, provenance-aware backend data under the existing session and scenario-ownership controls. The existing navigation is functional.
