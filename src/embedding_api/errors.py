"""Domain errors and the single error envelope every failure is rendered as.

Clients get one predictable shape for *every* non-2xx response:

    {"error": {"code": "input_too_long", "message": "...", "request_id": "...", "details": [...]}}

``code`` is a stable machine-readable identifier (safe to branch on), ``message`` is for humans,
``request_id`` lets support find the exact log lines. Internal details (stack traces, exception
text) are never leaked to the client; they go to the log under the same request id.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from embedding_api.metrics import ERRORS

logger = logging.getLogger(__name__)


class ErrorBody(BaseModel):
    code: str = Field(description="Stable machine-readable error code.", examples=["invalid_input"])
    message: str = Field(description="Human-readable explanation.")
    request_id: str | None = Field(default=None, description="Correlates with server logs.")
    details: list[dict[str, Any]] | None = Field(
        default=None, description="Per-field validation problems, when applicable."
    )


class ErrorResponse(BaseModel):
    error: ErrorBody


class APIError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        details: list[dict[str, Any]] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details
        self.headers = headers


class InvalidInput(APIError):
    status_code, code = 422, "invalid_input"


class InputTooLong(APIError):
    status_code, code = 422, "input_too_long"


class PayloadTooLarge(APIError):
    status_code, code = 413, "payload_too_large"


class Unauthorized(APIError):
    status_code, code = 401, "unauthorized"

    def __init__(self, message: str = "Missing or invalid API key.") -> None:
        super().__init__(message, headers={"WWW-Authenticate": "Bearer"})


class ModelNotFound(APIError):
    status_code, code = 404, "model_not_found"


class ModelNotReady(APIError):
    status_code, code = 503, "model_not_ready"

    def __init__(self, message: str = "Model is still loading; retry shortly.") -> None:
        super().__init__(message, headers={"Retry-After": "5"})


class Overloaded(APIError):
    status_code, code = 503, "overloaded"

    def __init__(self, message: str = "Server is at capacity; retry with backoff.") -> None:
        super().__init__(message, headers={"Retry-After": "1"})


class InferenceTimeout(APIError):
    status_code, code = 504, "timeout"


class InferenceFailed(APIError):
    status_code, code = 500, "inference_failed"


def error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    details: list[dict[str, Any]] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    body = ErrorResponse(
        error=ErrorBody(code=code, message=message, request_id=request_id, details=details)
    )
    ERRORS.labels(code=code).inc()
    return JSONResponse(
        status_code=status_code, content=body.model_dump(exclude_none=True), headers=headers
    )


async def _handle_api_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, APIError)
    log = logger.warning if exc.status_code < 500 else logger.error
    log("request failed", extra={"error_code": exc.code, "status": exc.status_code})
    return error_response(request, exc.status_code, exc.code, exc.message, exc.details, exc.headers)


async def _handle_validation_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    # Pydantic echoes the offending value back in `input`; for an embedding API that value is
    # the customer's text, so we deliberately drop it from both the response and the logs.
    details = [
        {"loc": list(err.get("loc", ())), "msg": err.get("msg", ""), "type": err.get("type", "")}
        for err in exc.errors()
    ]
    logger.info("validation failed", extra={"error_code": "validation_error", "errors": details})
    return error_response(request, 422, "validation_error", "Request validation failed.", details)


async def _handle_http_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    code = {404: "not_found", 405: "method_not_allowed", 413: PayloadTooLarge.code}.get(
        exc.status_code, "http_error"
    )
    headers = dict(exc.headers) if exc.headers else None
    return error_response(request, exc.status_code, code, str(exc.detail), headers=headers)


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(APIError, _handle_api_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_error)
    # Truly unexpected exceptions are caught by the outermost middleware (see middleware.py),
    # which logs the traceback and returns a generic 500 envelope.
