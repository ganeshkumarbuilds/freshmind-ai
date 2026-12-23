import json
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", extra="ignore", hide_input_in_errors=True
    )
    app_env: str = "development"
    app_name: str = "FreshMind AI"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    database_url: SecretStr | None = None
    jwt_secret_key: SecretStr = Field(min_length=32)
    jwt_issuer: str = "freshmind-ai"
    jwt_audience: str = "freshmind-planners"
    jwt_access_token_expire_minutes: int = Field(default=30, ge=1, le=120)
    cors_allowed_origins: str = "http://localhost:5173"
    artifact_root: Path = ROOT
    log_level: str = "INFO"
    rag_enabled: bool = True
    openrouter_api_key: SecretStr | None = None
    openrouter_model: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_timeout_seconds: float = Field(default=20, ge=1, le=60)
    openrouter_max_output_tokens: int = Field(default=1200, ge=64, le=1200)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_model_revision: str = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
    rag_top_k: int = Field(default=5, ge=1, le=10)
    rag_max_context_tokens: int = Field(default=3000, ge=500, le=5000)
    rag_max_tool_calls: int = Field(default=2, ge=1, le=4)

    @field_validator("app_env")
    @classmethod
    def validate_environment(cls, value):
        if value not in {"development", "test", "production"}:
            raise ValueError("Invalid application environment")
        return value

    @field_validator("artifact_root")
    @classmethod
    def artifact_location(cls, value):
        resolved = (
            (ROOT / value).resolve() if not value.is_absolute() else value.resolve()
        )
        return (
            resolved.parent.parent
            if resolved.name == "processed" and resolved.parent.name == "data"
            else resolved
        )

    @property
    def origins(self):
        raw = self.cors_allowed_origins.strip()
        values = (
            json.loads(raw)
            if raw.startswith("[")
            else [v.strip() for v in raw.split(",") if v.strip()]
        )
        if not isinstance(values, list) or any(
            not isinstance(v, str)
            or not v.startswith(("http://", "https://"))
            or "*" in v
            or not urlsplit(v).hostname
            or urlsplit(v).path
            or urlsplit(v).query
            or urlsplit(v).fragment
            or urlsplit(v).username
            for v in values
        ):
            raise ValueError("CORS requires explicit origins")
        return values

    def connection_url(self):
        secret = self.database_url
        if secret is None:
            raise ValueError("Database connection is unconfigured")
        try:
            url = make_url(secret.get_secret_value().removeprefix("jdbc:"))
            query = dict(url.query)
            if "user" in query and "password" in query and not url.username:
                url = url.set(
                    username=query.pop("user"), password=query.pop("password")
                )
                if "channelBinding" in query:
                    query["channel_binding"] = query.pop("channelBinding")
                url = url.set(query=query)
        except Exception:
            raise ValueError("Invalid PostgreSQL connection configuration") from None
        if (
            url.get_backend_name() not in ("postgresql", "postgres")
            or not url.host
            or not url.username
            or not url.password
            or not url.database
        ):
            raise ValueError("Authenticated PostgreSQL URL required")
        if url.host not in ("localhost", "127.0.0.1", "::1", "db") and url.query.get(
            "sslmode"
        ) not in ("require", "verify-ca", "verify-full"):
            raise ValueError("Remote PostgreSQL requires TLS")
        return url.set(drivername="postgresql+psycopg")
