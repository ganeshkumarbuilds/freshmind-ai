import asyncio
from types import SimpleNamespace

from backend.app.main import RequestBoundary


class DummyMetrics:
    def __init__(self):
        self.records = []

    def record(self, category, value=None):
        self.records.append(category)


def run_request(body):
    metrics = DummyMetrics()
    app_state = SimpleNamespace(state=SimpleNamespace(metrics=metrics))
    messages = []

    async def inner_app(scope, receive, send):
        await receive()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": b"OK",
            }
        )

    async def receive():
        return {
            "type": "http.request",
            "body": body,
            "more_body": False,
        }

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/test",
        "headers": [],
        "query_string": b"",
        "scheme": "http",
        "http_version": "1.1",
        "asgi": {"version": "3.0"},
        "app": app_state,
    }

    middleware = RequestBoundary(inner_app)

    async def execute():
        await middleware(scope, receive, send)

    asyncio.run(execute())

    response = next(
        message for message in messages if message["type"] == "http.response.start"
    )
    return response["status"], dict(response["headers"])


def test_request_boundary_security_headers():
    status, headers = run_request(b"small request")

    assert status == 200
    assert b"x-request-id" in headers
    assert headers[b"x-content-type-options"] == b"nosniff"
    assert headers[b"cache-control"] == b"no-store"


def test_request_boundary_oversized_body():
    status, headers = run_request(b"x" * 70000)

    assert status == 413
    assert b"x-request-id" in headers
    assert headers[b"x-content-type-options"] == b"nosniff"
    assert headers[b"cache-control"] == b"no-store"
