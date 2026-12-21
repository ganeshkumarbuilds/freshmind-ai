# Backend API

Phase 13 exposes verified historical experimental forecasts for June 6, 2024. All planner endpoints use `/api/v1`. Local Swagger is at `http://127.0.0.1:8000/docs` and the OpenAPI contract is at `/openapi.json`.

## Local workflow

Install the backend, deep-learning and development extras in the existing virtual environment with `python -m pip install -e ".[backend,deep-learning,dev]"`. Configure `.env` using `.env.example`, then apply migrations and publish the verified artifacts as described in [database integration](database-integration.md). Start `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000` from the repository root.

Register with `POST /api/v1/auth/register` and log in with `POST /api/v1/auth/login`. Both accept JSON `{"email":"planner@example.com","password":"example-password-123"}`. Login returns `access_token`, `token_type` and expiry metadata. Send `Authorization: Bearer <access_token>` for protected requests. `GET /auth/me` verifies the session; `POST /auth/logout` revokes it. Passwords use Argon2id and tokens expire after a configurable interval. Registration grants the planner role.

## Routes

| Method | Path relative to `/api/v1` | Purpose |
|---|---|---|
| GET | `/public/statistics` | Public verified population statistics |
| GET | `/auth/me` | Current user |
| POST | `/auth/register`, `/auth/login`, `/auth/logout` | Account and session lifecycle |
| GET | `/dashboard/overview`, `/dashboard/trends`, `/dashboard/stockout-risk`, `/dashboard/model-performance` | Dashboard metrics and historical trends |
| GET | `/stores`, `/stores/{store_id}`, `/products`, `/products/{product_id}`, `/series` | Catalog |
| GET | `/forecasts`, `/forecasts/{forecast_id}`, `/forecasts/{forecast_id}/uncertainty` | Published forecasts, default recommendation and calibrated intervals |
| GET | `/demand/history`, `/demand/reconstruction` | Historical observed sales and reconstructed demand |
| POST | `/inventory/recommend`, `/inventory/compare`, `/inventory/sensitivity` | Modified scenario and policy comparison |
| GET | `/explanations/{forecast_id}`, `/explanations/{forecast_id}/details`, `/models/importance` | Summary, local attribution and global importance |
| GET, POST | `/scenarios` | List and save owned scenarios |
| GET, PATCH, DELETE | `/scenarios/{scenario_id}` | Read, update and delete owned scenarios |

`/health/live` checks the process and `/health/ready` checks database access and active publication. Collection routes support bounded `limit` and `offset`, with a maximum limit of 100. Forecast filters support store, product, model (`A` or `DL-B`), category and June 6 date. Historical requests require store/product and bounded dates through June 5. Forecast IDs are stable publication-specific UUIDs. Unknown resources return 404 and invalid inputs return 422.

## Planner request examples

After authentication, request `GET /api/v1/forecasts?store_id=0&product_id=4` and choose the returned forecast ID. The detail contains prediction, model version, historical cutoff, uncertainty and default recommendation.

Send a JSON body to `/api/v1/inventory/recommend` or `/api/v1/inventory/compare`:

```json
{"forecast_id":"<returned forecast UUID>","stock":0.5,"incoming":0.5}
```

The planner uses normalized demand units, existing calibrated scenarios, shortage and surplus assumptions, and the original inventory optimizer. Responses include numerical inventory breakdown and explanation. Detailed Ridge attribution provides 18 features and neural attribution provides 28 lag contributions, with fidelity diagnostics and limitations. They explain the model prediction and optimization decision.

Save with `POST /api/v1/scenarios` using the same body plus `"name":"Example scenario"`. Update with `PATCH /api/v1/scenarios/{id}` and `{"name":"Updated","inputs":{"stock":1.0,"incoming":0.0}}`. Only the owning user can read, change or delete a saved scenario.

Errors contain an `error` and `request_id`, plus field locations/types for validation failures. Requests are limited to 64 KiB. A busy explanation worker returns 429. Unavailable resources or database connectivity return 503. CORS allows explicitly configured origins. Never put bearer tokens in URLs or logs.

For a disposable PostgreSQL instance on port 55432 with the verified publication, configure `data/processed/backend-local/.env.test` with its `DATABASE_URL` and run `python -m pytest backend/tests`. The normal-server smoke workflow is `python -m scripts.verify_backend`.
