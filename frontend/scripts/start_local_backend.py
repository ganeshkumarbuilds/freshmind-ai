"""Start the normal API against the verified local development publication."""

import os
import secrets
import sys
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy.engine import make_url


def main():
    root = Path(__file__).resolve().parents[2]
    local = dotenv_values(root / "data/processed/backend-local/.env.test")
    database = local.get("DATABASE_URL")
    if not database:
        raise SystemExit("Local PostgreSQL configuration is missing")
    url = make_url(database)
    if url.host != "127.0.0.1" or url.port != 55432:
        raise SystemExit(
            "Expected the isolated local PostgreSQL database on port 55432"
        )
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ.update(
        DATABASE_URL=database,
        APP_ENV="development",
        JWT_SECRET_KEY=secrets.token_urlsafe(48),
        CORS_ALLOWED_ORIGINS='["http://127.0.0.1:5173","http://localhost:5173"]',
    )
    import uvicorn

    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000, access_log=False)


if __name__ == "__main__":
    main()
