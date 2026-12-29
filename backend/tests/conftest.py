"""Guard all database integration tests to approved isolated staging databases."""

import os
from pathlib import Path

import pytest
from backend.app.config import Settings
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
STAGING_CONFIG = ROOT / "data/processed/backend-local/.env.test"
UTF8_STAGING_CONFIG = ROOT / "data/processed/backend-local/.env.test.utf8"
E2E_STAGING_CONFIG = ROOT / "data/processed/backend-local/.env.test.e2e"
TEST_SECRET = "offline-test-only-signing-secret-123456789"

CONFIGS = {
    "default": (STAGING_CONFIG, {"postgres", "freshmind"}),
    "utf8": (UTF8_STAGING_CONFIG, {"freshmind_staging_utf8"}),
    "e2e": (E2E_STAGING_CONFIG, {"freshmind_e2e"}),
}


def _parsed_database_url(value):
    try:
        settings = Settings(
            _env_file=None,
            app_env="test",
            database_url=value,
            jwt_secret_key=TEST_SECRET,
        )
        url = settings.connection_url()
    except (TypeError, ValueError):
        raise ValueError("Invalid disposable staging database configuration") from None

    if url.host != "127.0.0.1" or url.port != 55432:
        raise ValueError(
            "Database URL must target the approved isolated staging endpoint"
        )

    return url


def validate_disposable_database_url(value):
    _parsed_database_url(value)
    return value


def staging_database_url():
    """Read an approved CI URL or ignored local config, never root .env."""
    config_name = os.environ.get("FRESHMIND_TEST_DATABASE_CONFIG", "default")

    if config_name not in CONFIGS:
        raise ValueError("Unknown disposable staging database configuration")

    staging_config, allowed_databases = CONFIGS[config_name]

    environment_url = os.environ.get("FRESHMIND_TEST_DATABASE_URL")
    configured_url = (
        dotenv_values(staging_config).get("DATABASE_URL")
        if staging_config.is_file()
        else None
    )

    if environment_url:
        environment = _parsed_database_url(environment_url)

        if environment.database not in allowed_databases:
            raise ValueError(
                "Environment URL database is not approved for this test configuration"
            )

        if configured_url:
            configured = _parsed_database_url(configured_url)

            if configured.database not in allowed_databases:
                raise ValueError(
                    "Local staging database is not approved for this configuration"
                )

            if (environment.database, environment.username) != (
                configured.database,
                configured.username,
            ):
                raise ValueError(
                    "Test database identity differs from staging configuration"
                )

        return environment_url

    if configured_url:
        configured = _parsed_database_url(configured_url)

        if configured.database not in allowed_databases:
            raise ValueError(
                "Local staging database is not approved for this configuration"
            )

        return configured_url

    pytest.skip("Disposable PostgreSQL configuration unavailable")
