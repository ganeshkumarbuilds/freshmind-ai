"""Normal ASGI entry point for the local or deployed planner API."""

import logging
import secrets
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from .artifacts import Artifacts
from .auth import PASSWORD_HASHER, AttemptLimiter
from .config import Settings
from .copilot import Copilot
from .copilot import router as copilot_router
from .db import Database
from .operations import Metrics
from .routes import router
from .services import Explanations

log = logging.getLogger("freshmind.api")


class RequestBoundary:
    def __init__(self, app, max_bytes=65536):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request_id = str(uuid4())
        started = perf_counter()
        scope.setdefault("state", {})["request_id"] = request_id

        async def protected_send(message):
            if message["type"] == "http.response.start":
                status = message["status"]
                metrics = scope["app"].state.metrics
                category = (
                    "api_server_error"
                    if status >= 500
                    else "api_client_error"
                    if status >= 400
                    else "api_ok"
                )
                metrics.record(category, (perf_counter() - started) * 1000)
                if status == 401:
                    metrics.record("auth_failure")
                message.setdefault("headers", []).extend(
                    [
                        (b"x-request-id", request_id.encode()),
                        (b"x-content-type-options", b"nosniff"),
                        (b"cache-control", b"no-store"),
                    ]
                )
                log.info(
                    "request_id=%s method=%s status=%s",
                    request_id,
                    scope["method"],
                    message["status"],
                )
            await send(message)

        size = 0
        parts = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body = message.get("body", b"")
            size += len(body)
            if size > self.max_bytes:
                return await JSONResponse(
                    {"error": "Request body too large", "request_id": request_id},
                    status_code=413,
                )(scope, receive, protected_send)
            parts.append(body)
            if not message.get("more_body", False):
                break
        consumed = False

        async def bounded_receive():
            nonlocal consumed
            if consumed:
                return await receive()
            consumed = True
            return {"type": "http.request", "body": b"".join(parts), "more_body": False}

        await self.app(scope, bounded_receive, protected_send)


def create_app(settings=None):
    settings = settings or Settings()
    if settings.app_env == "production" and (
        settings.jwt_secret_key.get_secret_value()
        .lower()
        .startswith(("replace", "change", "placeholder"))
        or any(not v.startswith("https://") for v in settings.origins)
    ):
        raise ValueError(
            "Production requires a strong signing secret and HTTPS origins"
        )

    @asynccontextmanager
    async def lifespan(app):
        app.state.settings = settings
        app.state.database = None
        try:
            app.state.database = Database(settings)
        except ValueError:
            if settings.app_env == "production":
                raise
        app.state.artifacts = Artifacts(settings.artifact_root)
        app.state.statistics = app.state.artifacts.statistics()
        app.state.explanations = Explanations(app.state.artifacts)
        app.state.copilot = Copilot(settings)
        app.state.metrics = Metrics()
        app.state.limiter = AttemptLimiter()
        app.state.dummy_hash = PASSWORD_HASHER.hash(secrets.token_urlsafe(32))
        try:
            yield
        finally:
            app.state.explanations.close()
            if app.state.database:
                app.state.database.close()

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        lifespan=lifespan,
        docs_url=None if settings.app_env == "production" else "/docs",
        redoc_url=None if settings.app_env == "production" else "/redoc",
    )
    app.add_middleware(RequestBoundary)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
        allow_credentials=False,
        expose_headers=["X-Request-ID"],
    )

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return JSONResponse(
            dict(
                error=exc.detail, request_id=getattr(request.state, "request_id", None)
            ),
            status_code=exc.status_code,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(
            dict(
                error="Request validation failed",
                request_id=getattr(request.state, "request_id", None),
                fields=[
                    {"location": list(e["loc"]), "type": e["type"]}
                    for e in exc.errors()
                ],
            ),
            status_code=422,
        )

    @app.exception_handler(SQLAlchemyError)
    async def database_error(request: Request, exc: SQLAlchemyError):
        return JSONResponse(
            dict(
                error="Database unavailable",
                request_id=getattr(request.state, "request_id", None),
            ),
            status_code=503,
        )

    @app.exception_handler(ValueError)
    async def invalid_value(request: Request, exc: ValueError):
        return JSONResponse(
            dict(
                error="Invalid or incompatible request",
                request_id=getattr(request.state, "request_id", None),
            ),
            status_code=422,
        )

    @app.exception_handler(RuntimeError)
    @app.exception_handler(OSError)
    async def resource_error(request: Request, exc):
        return JSONResponse(
            dict(
                error="Resource unavailable",
                request_id=getattr(request.state, "request_id", None),
            ),
            status_code=503,
        )

    @app.get("/health/live")
    def live():
        return {"status": "live"}

    @app.get("/health/ready")
    def ready(request: Request):
        try:
            ok = (
                request.app.state.database is not None
                and request.app.state.database.ready()
            )
            if ok:
                from sqlalchemy import select

                from .models import Publication

                with request.app.state.database.sessions() as session:
                    ok = (
                        session.scalar(
                            select(Publication.id).where(Publication.active.is_(True))
                        )
                        is not None
                    )
        except SQLAlchemyError:
            ok = False
        if not ok:
            raise HTTPException(503, "Database not ready")
        return {
            "status": "ready",
            "artifact_publication": request.app.state.artifacts.publication_id,
        }

    app.include_router(router)
    app.include_router(copilot_router)
    return app


app = create_app()
