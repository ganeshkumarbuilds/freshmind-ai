import argparse
import json

from backend.app.artifacts import Artifacts
from backend.app.config import Settings
from backend.app.db import Database
from backend.app.operations import verify_release


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--activate-compatible", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    db = Database(settings)
    try:
        with db.sessions.begin() as session:
            print(
                json.dumps(
                    verify_release(
                        session,
                        Artifacts(settings.artifact_root),
                        args.activate_compatible,
                    ),
                    default=str,
                )
            )
    finally:
        db.close()


if __name__ == "__main__":
    main()
