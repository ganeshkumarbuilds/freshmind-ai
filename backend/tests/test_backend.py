"""Disposable PostgreSQL integration and strict HTTP/ML parity checks."""

import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import jwt
import pandas as pd
import pytest
from backend.app.config import Settings
from backend.app.db import Database
from backend.app.models import (
    Forecast,
    Publication,
    RecommendationSummary,
    User,
)
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def settings():
    from backend.tests.conftest import staging_database_url

    value = staging_database_url()
    result = Settings(
        app_env="test",
        database_url=value,
        jwt_secret_key=secrets.token_urlsafe(48),
        cors_allowed_origins="http://localhost:5173",
        artifact_root=ROOT,
    )
    url = result.connection_url()
    assert url.host == "127.0.0.1" and url.port == 55432
    return result


@pytest.fixture(scope="module")
def client(settings):
    from backend.app.main import create_app

    with TestClient(create_app(settings)) as c:
        yield c


def test_settings_and_password_validation():
    from backend.app.auth import (
        PASSWORD_HASHER,
        AttemptLimiter,
        verify_password,
        verify_token,
    )
    from backend.app.schemas import Credentials, InventoryInput
    from fastapi import HTTPException
    from pydantic import ValidationError

    s = Settings(
        app_env="test",
        database_url="postgresql://user:pass@localhost/db",
        jwt_secret_key="a" * 32,
        cors_allowed_origins='["http://localhost:5173"]',
    )
    assert s.connection_url().drivername == "postgresql+psycopg" and s.origins == [
        "http://localhost:5173"
    ]
    jdbc = Settings(
        app_env="test",
        database_url="jdbc:postgresql://example.neon.tech/db?user=planner&password=dummy&sslmode=require&channelBinding=require",
        jwt_secret_key="a" * 32,
    ).connection_url()
    assert jdbc.username == "planner" and jdbc.query["channel_binding"] == "require"
    assert "password" not in jdbc.query
    for bad in ("sqlite:///x", "postgresql://user:pass@remote.example/db", "invalid"):
        with pytest.raises(ValueError):
            Settings(
                app_env="test", database_url=bad, jwt_secret_key="a" * 32
            ).connection_url()
    with pytest.raises(ValueError):
        _ = Settings(
            app_env="test", jwt_secret_key="a" * 32, cors_allowed_origins="*"
        ).origins
    with pytest.raises(ValidationError):
        Credentials(email="test@example.com", password="short")
    with pytest.raises(ValidationError):
        InventoryInput(stock=-1, incoming=0)
    with pytest.raises(ValidationError):
        InventoryInput(stock=float("inf"), incoming=0)
    hashed = PASSWORD_HASHER.hash("test-password-123")
    assert (
        hashed.startswith("$argon2id$")
        and verify_password(hashed, "test-password-123")
        and not verify_password(hashed, "bad")
        and not verify_password("invalid", "bad")
    )
    limiter = AttemptLimiter(limit=1)
    limiter.check("x")
    with pytest.raises(HTTPException, match="Too many"):
        limiter.check("x")
    limiter.clear("x")
    limiter.check("x")
    with pytest.raises(HTTPException):
        verify_token(s, "invalid")


def test_jwt_round_trip_enforces_hs256_and_registered_claims():
    from types import SimpleNamespace

    from backend.app.auth import encode_token, verify_token
    from fastapi import HTTPException

    settings = Settings(
        app_env="test",
        jwt_secret_key="offline-jwt-regression-secret-" + "x" * 64,
    )
    key = settings.jwt_secret_key.get_secret_value()
    expires = datetime.now(UTC) + timedelta(minutes=5)
    token = encode_token(settings, SimpleNamespace(id=42), "session-42", expires)
    assert verify_token(settings, token) == (42, "session-42")

    claims = jwt.decode(
        token, key, algorithms=["HS256"], options={"verify_signature": False}
    )
    invalid_tokens = (
        jwt.encode(claims, key, algorithm="HS512"),
        jwt.encode({**claims, "iss": "wrong-issuer"}, key, algorithm="HS256"),
        jwt.encode(
            {key: value for key, value in claims.items() if key != "jti"},
            key,
            algorithm="HS256",
        ),
        jwt.encode(
            {**claims, "exp": datetime.now(UTC) - timedelta(minutes=1)},
            key,
            algorithm="HS256",
        ),
    )
    for invalid in invalid_tokens:
        with pytest.raises(HTTPException) as error:
            verify_token(settings, invalid)
        assert error.value.status_code == 401


def test_staging_database_target_is_loopback_55432_only():
    from backend.tests.conftest import validate_disposable_database_url

    accepted = "postgresql+psycopg://planner:test-only@127.0.0.1:55432/freshmind_test"
    assert validate_disposable_database_url(accepted) == accepted
    for rejected in (
        "postgresql+psycopg://planner:test-only@127.0.0.1:5432/freshmind_test",
        "postgresql+psycopg://planner:test-only@localhost:55432/freshmind_test",
        "postgresql+psycopg://planner:test-only@db:55432/freshmind_test",
    ):
        with pytest.raises(ValueError, match="approved isolated staging endpoint"):
            validate_disposable_database_url(rejected)


def test_utf8_staging_config_is_selected_without_changing_default(monkeypatch):
    from backend.tests.conftest import staging_database_url
    from sqlalchemy.engine import make_url

    monkeypatch.delenv("FRESHMIND_TEST_DATABASE_URL", raising=False)
    monkeypatch.setenv("FRESHMIND_TEST_DATABASE_CONFIG", "utf8")
    url = make_url(staging_database_url())
    assert (url.host, url.port, url.database, url.username) == (
        "127.0.0.1",
        55432,
        "freshmind_staging_utf8",
        "freshmind",
    )


def test_e2e_database_config_is_separate_from_populated_staging(monkeypatch):
    from backend.tests.conftest import staging_database_url
    from sqlalchemy.engine import make_url

    monkeypatch.delenv("FRESHMIND_TEST_DATABASE_URL", raising=False)
    monkeypatch.setenv("FRESHMIND_TEST_DATABASE_CONFIG", "e2e")
    url = make_url(staging_database_url())
    assert (url.host, url.port, url.database, url.username) == (
        "127.0.0.1",
        55432,
        "freshmind_e2e",
        "freshmind",
    )


@pytest.mark.postgres
def test_publication_and_constraints(settings):
    from backend.app.artifacts import Artifacts
    from backend.app.publication import publish

    db = Database(settings)
    a = Artifacts(ROOT)
    try:
        with db.sessions.begin() as session:
            receipt = publish(session, a)
            assert receipt["forecasts"] == 100000 and receipt["reused"]
            assert session.scalar(select(func.count()).select_from(Forecast)) == 100000
            assert (
                session.scalar(select(func.count()).select_from(RecommendationSummary))
                == 100000
            )
            assert (
                session.scalar(
                    select(func.count())
                    .select_from(Publication)
                    .where(Publication.active.is_(True))
                )
                == 1
            )
            assert (
                session.execute(text("SELECT count(*) FROM stores")).scalar_one() == 898
            )
            assert (
                session.execute(text("SELECT count(*) FROM products")).scalar_one()
                == 865
            )
            assert (
                session.execute(text("SELECT count(*) FROM series")).scalar_one()
                == 50000
            )
        with db.sessions() as session:
            with pytest.raises(IntegrityError):
                session.execute(
                    text("INSERT INTO series (store_id,product_id) VALUES (-1,-1)")
                )
                session.commit()
            session.rollback()
            assert session.scalar(select(func.count()).select_from(Forecast)) == 100000
        with db.sessions() as session:
            with pytest.raises(IntegrityError):
                session.execute(
                    text("INSERT INTO forecasts SELECT * FROM forecasts LIMIT 1")
                )
                session.commit()
            session.rollback()
            assert session.scalar(select(func.count()).select_from(Forecast)) == 100000
        assert db.ready()
    finally:
        db.close()


@pytest.mark.postgres
def test_new_publication_rollback(settings):
    from backend.app.artifacts import Artifacts
    from backend.app.publication import publish

    db = Database(settings)
    artifacts = Artifacts(ROOT)
    original = artifacts.publication_id
    artifacts.publication_id = secrets.token_hex(32)
    try:
        with db.sessions() as session:
            receipt = publish(session, artifacts)
            assert receipt["forecasts"] == 100000 and not receipt["reused"]
            session.rollback()
            assert session.get(Publication, artifacts.publication_id) is None
            assert session.get(Publication, original).active
    finally:
        db.close()


@pytest.mark.postgres
def test_cached_neural_detail_does_not_require_model_preflight(settings, monkeypatch):
    from backend.app import services
    from backend.app.artifacts import Artifacts

    def unavailable():
        raise RuntimeError("Heavy operation unavailable")

    monkeypatch.setattr(services, "heavy_preflight", unavailable)
    artifacts = Artifacts(ROOT)
    sample = pd.read_parquet(
        artifacts.explanations / "representative-members.parquet"
    ).iloc[0]
    db = Database(settings)
    explanations = services.Explanations(artifacts)
    try:
        with db.sessions() as session:
            cached = session.execute(
                services.forecast_query(
                    int(sample.store_id), int(sample.product_id), "DL-B"
                )
            ).one()[0]
            result = explanations.compute(cached, "detailed")
            assert result["computation"]["cache"] == "precomputed"
            assert len(result["local"]["contributions"]) == 28
            uncached = session.execute(services.forecast_query(0, 4, "DL-B")).one()[0]
            with pytest.raises(RuntimeError, match="Heavy operation unavailable"):
                explanations.compute(uncached, "detailed")
    finally:
        explanations.close()
        db.close()


@pytest.mark.postgres
def test_complete_workflow(client, settings):
    from freshmind.optimization.inventory import Scenario
    from freshmind.optimization.planner import PlannerRequest, recommend

    base = "/api/v1"
    timings = {}

    def call(method, path, status=200, **kwargs):
        started = time.perf_counter()
        r = client.request(method, path, **kwargs)
        timings.setdefault(path, []).append(time.perf_counter() - started)
        assert r.status_code == status, (path, r.status_code, r.text[:300])
        return r.json() if r.content else None

    assert call("GET", "/health/live")["status"] == "live"
    assert call("GET", "/health/ready")["status"] == "ready"
    stats = call("GET", base + "/public/statistics")
    assert (
        stats["series_count"],
        stats["stores"],
        stats["products"],
        stats["cities"],
    ) == (50000, 898, 865, 18)
    call("GET", base + "/dashboard/overview", 401)
    email = f"test-{secrets.token_hex(8)}@example.com"
    password = secrets.token_urlsafe(20)
    credentials = dict(email=email, password=password)
    user = call("POST", base + "/auth/register", 201, json=credentials)
    assert user["role"] == "planner" and "password_hash" not in user
    call("POST", base + "/auth/register", 409, json=credentials)
    call("POST", base + "/auth/register", 422, json={**credentials, "role": "admin"})
    call(
        "POST", base + "/auth/login", 401, json={**credentials, "password": "incorrect"}
    )
    token = call("POST", base + "/auth/login", json=credentials)["access_token"]
    headers = {"Authorization": "Bearer " + token}
    assert call("GET", base + "/auth/me", headers=headers)["id"] == user["id"]
    db = Database(settings)
    with db.sessions() as s:
        saved = s.get(User, user["id"])
        assert (
            saved.password_hash.startswith("$argon2id$")
            and password not in saved.password_hash
        )
    expired = jwt.encode(
        dict(
            sub=str(user["id"]),
            jti="expired",
            iss=settings.jwt_issuer,
            aud=settings.jwt_audience,
            iat=datetime.now(UTC) - timedelta(hours=2),
            exp=datetime.now(UTC) - timedelta(hours=1),
        ),
        settings.jwt_secret_key.get_secret_value(),
        algorithm="HS256",
    )
    call("GET", base + "/auth/me", 401, headers={"Authorization": "Bearer " + expired})
    call("GET", base + "/auth/me", 401, headers={"Authorization": "Bearer bad"})
    overview = call("GET", base + "/dashboard/overview", headers=headers)
    assert sum(x["forecasts"] for x in overview["models"]) == 100000
    call("GET", base + "/dashboard/model-performance", headers=headers)
    call("GET", base + "/dashboard/stockout-risk", headers=headers, params={"limit": 3})
    call(
        "GET",
        base + "/dashboard/trends",
        headers=headers,
        params={
            "store_id": 0,
            "product_id": 4,
            "start": "2024-06-01",
            "end": "2024-06-05",
        },
    )
    assert (
        len(
            call("GET", base + "/stores", headers=headers, params={"limit": 2})["items"]
        )
        == 2
    )
    call("GET", base + "/stores/0", headers=headers)
    call("GET", base + "/stores/-1", 404, headers=headers)
    call("GET", base + "/products", headers=headers, params={"search": "4", "limit": 2})
    call("GET", base + "/products/4", headers=headers)
    call("GET", base + "/products/-1", 404, headers=headers)
    assert (
        len(
            call(
                "GET",
                base + "/series",
                headers=headers,
                params={"store_id": 0, "product_id": 4},
            )["items"]
        )
        == 1
    )
    call("GET", base + "/forecasts", 422, headers=headers, params={"limit": 101})
    call(
        "GET",
        base + "/forecasts",
        404,
        headers=headers,
        params={"forecast_date": "2024-06-07"},
    )
    records = call(
        "GET",
        base + "/forecasts",
        headers=headers,
        params={"store_id": 0, "product_id": 4},
    )["items"]
    assert len(records) == 2
    a = next(r for r in records if r["model"] == "A")
    b = next(r for r in records if r["model"] == "DL-B")
    fid = a["id"]
    path = base + "/forecasts/" + fid
    source = pd.read_parquet(
        ROOT / "data/processed/inventory-v1/final/recommendations.parquet",
        filters=[("store_id", "==", 0), ("product_id", "==", 4), ("model", "==", "A")],
    ).iloc[0]
    assert call("GET", path, headers=headers)["prediction"] == pytest.approx(
        source.prediction, abs=1e-12
    )
    assert call("GET", path + "/uncertainty", headers=headers)[
        "lower_90"
    ] == pytest.approx(source.lower_90)
    call("GET", base + "/forecasts/unknown", 404, headers=headers)
    hist = call(
        "GET",
        base + "/demand/history",
        headers=headers,
        params={
            "store_id": 0,
            "product_id": 4,
            "start": "2024-06-05",
            "end": "2024-06-05",
        },
    )
    assert len(hist["history"]) == 1
    call(
        "GET",
        base + "/demand/reconstruction",
        headers=headers,
        params={
            "store_id": 0,
            "product_id": 4,
            "start": "2024-06-06",
            "end": "2024-06-06",
        },
        status=422,
    )
    body = dict(forecast_id=fid, stock=0.5, incoming=0.5)
    direct = recommend(
        ROOT / "data/processed/inventory-v1/final",
        PlannerRequest(0, 4, date(2024, 6, 6), "A", Scenario(stock=0.5, incoming=0.5)),
    )
    result = call("POST", base + "/inventory/recommend", headers=headers, json=body)
    assert result["inventory"]["final_order"] == pytest.approx(
        direct.recommendation.order, abs=1e-12
    )
    call(
        "POST",
        base + "/inventory/recommend",
        422,
        headers=headers,
        json={**body, "stock": -1},
    )
    assert (
        len(
            call("POST", base + "/inventory/compare", headers=headers, json=body)[
                "comparison"
            ]
        )
        == 2
    )
    assert (
        len(
            call("POST", base + "/inventory/sensitivity", headers=headers, json=body)[
                "scenarios"
            ]
        )
        == 6
    )
    call("GET", base + "/explanations/" + fid, headers=headers)
    explained = call("GET", base + "/explanations/" + fid + "/details", headers=headers)
    assert len(explained["local"]["features"]) == 18
    # Exercise one cached neural attribution and one uncached sequence.
    sample = pd.read_parquet(
        ROOT / "data/processed/explainability-v1/june06/representative-members.parquet"
    ).iloc[0]
    cached = call(
        "GET",
        base + "/forecasts",
        headers=headers,
        params={
            "store_id": int(sample.store_id),
            "product_id": int(sample.product_id),
            "model": "DL-B",
        },
    )["items"][0]
    assert (
        len(
            call(
                "GET",
                base + "/explanations/" + cached["id"] + "/details",
                headers=headers,
            )["local"]["contributions"]
        )
        == 28
    )
    call("GET", base + "/explanations/" + cached["id"] + "/details", headers=headers)
    assert (
        len(
            call(
                "GET", base + "/explanations/" + b["id"] + "/details", headers=headers
            )["local"]["contributions"]
        )
        == 28
    )
    call("GET", base + "/models/importance", headers=headers, params={"model": "A"})
    call("GET", base + "/models/importance", headers=headers, params={"model": "DL-B"})

    def concurrent_forecast(_):
        started = time.perf_counter()
        response = client.get(path, headers=headers)
        assert response.status_code == 200 and response.json()["id"] == fid
        return time.perf_counter() - started

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as executor:
        timings["concurrent_forecast_seconds"] = list(
            executor.map(concurrent_forecast, range(6))
        )
    timings["concurrent_wall_seconds"] = [time.perf_counter() - started]
    saved = call(
        "POST",
        base + "/scenarios",
        201,
        headers=headers,
        json={**body, "name": "test scenario"},
    )
    sid = saved["id"]
    sp = base + f"/scenarios/{sid}"
    assert call("GET", sp, headers=headers)["id"] == sid
    assert len(call("GET", base + "/scenarios", headers=headers)["items"]) >= 1
    changed = call(
        "PATCH",
        sp,
        headers=headers,
        json={"name": "updated", "inputs": {"stock": 1.0, "incoming": 0.0}},
    )
    assert changed["name"] == "updated"
    other = dict(email=f"test-{secrets.token_hex(8)}@example.com", password=password)
    other_user = call("POST", base + "/auth/register", 201, json=other)
    other_token = call("POST", base + "/auth/login", json=other)["access_token"]
    other_h = {"Authorization": "Bearer " + other_token}
    call("GET", sp, 404, headers=other_h)
    call("PATCH", sp, 404, headers=other_h, json={"name": "forbidden"})
    call("DELETE", sp, 404, headers=other_h)
    call("DELETE", sp, 204, headers=headers)
    call("GET", sp, 404, headers=headers)
    call("POST", base + "/auth/logout", 204, headers=headers)
    call("GET", base + "/auth/me", 401, headers=headers)
    assert client.post(base + "/auth/login", content=b"x" * 70000).status_code == 413
    assert (
        client.options(
            base + "/forecasts",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        ).status_code
        == 200
    )
    # Test-created accounts only are removed from the disposable database.
    with db.sessions.begin() as session:
        for uid in (user["id"], other_user["id"]):
            session.execute(
                text("DELETE FROM audit_events WHERE user_id=:uid"), {"uid": uid}
            )
            session.delete(session.get(User, uid))
    db.close()
    path = ROOT / "data/processed/backend-local/endpoint-timings.json"
    path.write_text(json.dumps(timings, indent=2))


def test_default_config_accepts_approved_ci_database(monkeypatch, tmp_path):
    from backend.tests import conftest

    missing_config = tmp_path / "missing.env"
    monkeypatch.setitem(
        conftest.CONFIGS,
        "default",
        (missing_config, {"postgres", "freshmind"}),
    )
    monkeypatch.setenv(
        "FRESHMIND_TEST_DATABASE_URL",
        "postgresql+psycopg://planner:test-only@127.0.0.1:55432/freshmind",
    )
    monkeypatch.delenv("FRESHMIND_TEST_DATABASE_CONFIG", raising=False)

    assert conftest.staging_database_url().endswith("/freshmind")


def test_unapproved_database_names_are_rejected(monkeypatch):
    from backend.tests import conftest

    cases = (
        ("default", "production"),
        ("utf8", "freshmind"),
        ("e2e", "freshmind_staging_utf8"),
    )

    for config_name, database_name in cases:
        monkeypatch.setenv("FRESHMIND_TEST_DATABASE_CONFIG", config_name)
        monkeypatch.setenv(
            "FRESHMIND_TEST_DATABASE_URL",
            f"postgresql+psycopg://planner:test-only@127.0.0.1:55432/{database_name}",
        )

        with pytest.raises(ValueError, match="not approved"):
            conftest.staging_database_url()
