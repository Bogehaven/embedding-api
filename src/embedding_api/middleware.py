"""Outermost ASGI middleware: request id, access log, HTTP metrics, body-size limit and a
last-resort 500 handler.

Written as plain ASGI (not ``BaseHTTPMiddleware``) so it adds no per-request task/stream overhead
and context variables set here are visible to everything downstream.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from typing import Any

from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from embedding_api import metrics
from embedding_api.errors import PayloadTooLarge, error_response
from embedding_api.logging_config import request_id_ctx

logger = logging.getLogger("embedding_api.access")

_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._\-]{1,128}$")
_QUIET_PATHS = {"/health/live", "/health/ready", "/metrics"}


class ObservabilityMiddleware:
    def __init__(self, app: ASGIApp, *, max_request_bytes: int) -> None:
        self.app = app
        self.max_request_bytes = max_request_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Honour an upstream id (gateway / caller) so a request can be traced end-to-end;
        # validate it, since it is echoed into logs and headers.
        incoming = _header(scope, b"x-request-id")
        request_id = (
            incoming if incoming and _VALID_REQUEST_ID.match(incoming) else uuid.uuid4().hex
        )
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_ctx.set(request_id)

        started = time.perf_counter()
        status = 500
        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = message["status"]
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode()))
                message = {**message, "headers": headers}
            await send(message)

        received = 0

        async def receive_wrapper() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_request_bytes:
                    # Chunked upload without Content-Length that turned out too big. Must be an
                    # HTTPException: FastAPI re-raises those from body parsing but turns any
                    # other exception into a generic 400.
                    raise StarletteHTTPException(413, self._too_large_msg())
            return message

        try:
            declared = _header(scope, b"content-length")
            if declared and declared.isdigit() and int(declared) > self.max_request_bytes:
                # Reject before reading a single byte of the body.
                await error_response(
                    Request(scope), 413, PayloadTooLarge.code, self._too_large_msg()
                )(scope, receive, send_wrapper)
            else:
                await self.app(scope, receive_wrapper, send_wrapper)
        except Exception:
            logger.exception("unhandled exception")
            if not response_started:
                await error_response(
                    Request(scope), 500, "internal_error", "Internal server error."
                )(scope, receive, send_wrapper)
        finally:
            elapsed = time.perf_counter() - started
            route = _route_template(scope)
            method = scope["method"]
            metrics.HTTP_REQUESTS.labels(method, route, str(status)).inc()
            metrics.HTTP_LATENCY.labels(method, route).observe(elapsed)
            if scope["path"] not in _QUIET_PATHS or status >= 400:
                logger.info(
                    "request",
                    extra={
                        "method": method,
                        "path": scope["path"],
                        "status": status,
                        "duration_ms": round(elapsed * 1000, 2),
                        "client": (scope.get("client") or ("-",))[0],
                    },
                )
            request_id_ctx.reset(token)

    def _too_large_msg(self) -> str:
        return f"Request body exceeds {self.max_request_bytes} bytes."


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key == name:
            decoded: str = value.decode("latin-1")
            return decoded
    return None


def _route_template(scope: Scope) -> str:
    """Label metrics by route *template*, never raw path: unbounded label values kill Prometheus."""
    route: Any = scope.get("route")
    path = getattr(route, "path", None)
    return path if isinstance(path, str) else "unmatched"
