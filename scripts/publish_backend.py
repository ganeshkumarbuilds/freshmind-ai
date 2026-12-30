from sqlalchemy import text

from backend.app.artifacts import Artifacts
from backend.app.config import Settings
from backend.app.db import Database
from backend.app.publication import publish

if __name__ == "__main__":
    settings = Settings()
    db = Database(settings)
    try:
        with db.sessions.begin() as session:
            session.execute(
                text(
                    "SET LOCAL idle_in_transaction_session_timeout = '15min'"
                )
            )
            print(publish(session, Artifacts(settings.artifact_root)))
    finally:
        db.close()
