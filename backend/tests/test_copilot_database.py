"""Disposable PostgreSQL/pgvector migration and retrieval fixture for CI."""

import os
import secrets

import numpy as np
import pytest
from backend.app import knowledge
from backend.app.config import Settings
from backend.app.db import Database
from backend.app.knowledge import digest, retrieve, vector_available
from backend.app.models import KnowledgePublication
from backend.tests.conftest import staging_database_url
from sqlalchemy import select


class FixtureEmbedder:
    version = "deterministic-fixture-v1"

    def encode(self, texts):
        result = np.zeros((len(texts), 384), dtype=np.float32)
        result[:, 0] = 1
        return result


class UnavailableEmbedder(FixtureEmbedder):
    def encode(self, texts):
        raise RuntimeError("embedding unavailable")


@pytest.mark.postgres
def test_transactional_fixture_retrieval(monkeypatch, tmp_path):
    url = staging_database_url()
    settings = Settings(
        database_url=url, app_env="test", jwt_secret_key=secrets.token_urlsafe(48)
    )
    target = settings.connection_url()
    if target.host != "127.0.0.1" or target.port != 55432:
        raise ValueError(
            "Database URL must target the approved isolated staging endpoint"
        )
    db = Database(settings)
    try:
        with db.sessions() as session:
            prior = session.scalar(
                select(KnowledgePublication.id).where(
                    KnowledgePublication.active.is_(True)
                )
            )
            version = [secrets.token_hex(16)]
            chunks = knowledge.chunk_markdown(
                "# Inventory\nCritical fractile inventory evidence"
            )
            monkeypatch.setattr(
                knowledge,
                "documents",
                lambda root: [
                    ("fixture.md", "Inventory evidence", digest(version[0]), chunks)
                ],
            )
            first = knowledge.publish_knowledge(session, tmp_path, FixtureEmbedder())
            assert first["computed_embeddings"] == 1
            assert knowledge.publish_knowledge(session, tmp_path, FixtureEmbedder())[
                "reused"
            ]
            evidence, mode = retrieve(
                session, "critical fractile", 5, FixtureEmbedder()
            )
            assert len(evidence) == 1 and evidence[0]["source"] == "fixture.md"
            assert mode == (
                "hybrid-pgvector" if vector_available(session) else "hybrid-local-exact"
            )
            assert (
                retrieve(session, "critical fractile", 5, UnavailableEmbedder())[1]
                == "keyword"
            )
            if os.environ.get("REQUIRE_PGVECTOR") == "1":
                assert mode == "hybrid-pgvector"
            version[0] += "changed"
            second = knowledge.publish_knowledge(session, tmp_path, FixtureEmbedder())
            assert (
                second["publication"] != first["publication"]
                and second["computed_embeddings"] == 0
            )
            keyword = knowledge.publish_knowledge(session, tmp_path, None)
            assert keyword["embedding_version"] == "keyword-only"
            assert (
                retrieve(session, "critical fractile", 5, FixtureEmbedder())[1]
                == "keyword"
            )
            session.rollback()
            assert (
                session.scalar(
                    select(KnowledgePublication.id).where(
                        KnowledgePublication.active.is_(True)
                    )
                )
                == prior
            )
    finally:
        db.close()
