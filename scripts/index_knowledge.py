"""Publish the explicit FreshMind knowledge corpus to the configured database."""

import argparse
import json

from backend.app.config import Settings
from backend.app.db import Database
from backend.app.knowledge import Embedder, publish_knowledge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyword-only", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    db = Database(settings)
    try:
        with db.sessions.begin() as session:
            result = publish_knowledge(
                session,
                settings.artifact_root,
                None if args.keyword_only else Embedder(settings, allow_download=True),
            )
        print(json.dumps(result))
    finally:
        db.close()


if __name__ == "__main__":
    main()
