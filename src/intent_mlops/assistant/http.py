"""Bounded requests, redacted errors and low-cardinality HTTP observations."""
import logging
import re
import sqlite3
import threading
from collections import defaultdict, deque
from time import perf_counter
from uuid import uuid4

from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

from intent_mlops.idempotency import IdempotencyConflict, PredictionInProgress
from intent_mlops.support.store import SupportError

LOGGER = logging.getLogger("luma.http")
CODES = {401: "UNAUTHENTICATED", 403: "FORBIDDEN", 404: "NOT_FOUND", 409: "VERSION_CONFLICT",
         413: "PAYLOAD_TOO_LARGE", 422: "VALIDATION_ERROR", 429: "RATE_LIMITED", 503: "DEPENDENCY_UNAVAILABLE"}


def error_response(request_id, status, detail, code=None, headers=None):
    return JSONResponse({"detail": detail, "code": code or CODES.get(status, "HTTP_ERROR"),
                         "request_id": request_id}, status_code=status, headers=headers)


class HTTPMetrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.counts = defaultdict(int)
        self.times = defaultdict(lambda: deque(maxlen=10000))

    def observe(self, route, status, elapsed):
        with self.lock:
            self.counts[(route, status)] += 1
            self.times[route].append(elapsed)

    def report(self):
        with self.lock:
            return {"http": [{"route": route, "status": status, "count": count}
                             for (route, status), count in sorted(self.counts.items())],
                    "latency_ms": [{"route": route, "samples": len(values),
                        "p50": sorted(values)[int((len(values) - 1) * .5)],
                        "p95": sorted(values)[int((len(values) - 1) * .95)]}
                        for route, values in sorted(self.times.items()) if values]}


class Boundary:
    def __init__(self, app, *, metrics, max_body=65536, secure=False):
        self.app, self.metrics, self.max_body, self.secure = app, metrics, max_body, secure

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        incoming = headers.get(b"x-request-id", b"").decode("latin1")
        request_id = incoming if re.fullmatch(r"[A-Za-z0-9_-]{8,64}", incoming) else uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        start, status = perf_counter(), 500

        async def observed(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                extra = {"x-request-id": request_id, "cache-control": "no-store", "x-content-type-options": "nosniff",
                         "referrer-policy": "same-origin", "x-frame-options": "DENY",
                         "content-security-policy": "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"}
                if self.secure:
                    extra["strict-transport-security"] = "max-age=31536000"
                if scope.get("path", "").startswith("/auth/"):
                    extra["referrer-policy"] = "no-referrer"
                message["headers"] = [(k, v) for k, v in message.get("headers", []) if k.decode().lower() not in extra]
                message["headers"] += [(k.encode(), v.encode()) for k, v in extra.items()]
            await send(message)

        try:
            # Read only a bounded body, including chunked requests and misleading Content-Length.
            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                body.extend(message.get("body", b""))
                if len(body) > self.max_body:
                    return await error_response(request_id, 413, "Nội dung gửi quá lớn")(scope, receive, observed)
                if not message.get("more_body", False):
                    break
            delivered = False

            async def replay():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            await self.app(scope, replay, observed)
        finally:
            elapsed = (perf_counter() - start) * 1000
            route = getattr(scope.get("route"), "path", "unmatched")
            self.metrics.observe(route, status, elapsed)
            LOGGER.info("request_id=%s method=%s route=%s status=%s duration_ms=%.3f", request_id, scope["method"], route, status, elapsed)


def install_http(app, *, secure=False, max_body=65536):
    metrics = HTTPMetrics()
    app.state.http_metrics = metrics
    app.add_middleware(Boundary, metrics=metrics, secure=secure, max_body=max_body)

    async def handle(request, exc):
        status = getattr(exc, "status", getattr(exc, "status_code", 500))
        detail, code, headers = "Dịch vụ chưa sẵn sàng. Vui lòng thử lại với mã thao tác cũ", None, None
        if isinstance(exc, SupportError):
            detail, code = str(exc), exc.code
            if status == 429:
                headers = {"Retry-After": "60"}
        elif isinstance(exc, HTTPException):
            detail, headers = exc.detail, exc.headers
        elif isinstance(exc, IdempotencyConflict):
            status, detail, code = 409, "Mã thao tác đã được dùng với thông tin khác", "IDEMPOTENCY_CONFLICT"
        elif isinstance(exc, PredictionInProgress):
            status, detail, code, headers = 409, "Yêu cầu đang được xử lý", "REQUEST_IN_PROGRESS", {"Retry-After": "1"}
        elif isinstance(exc, RequestValidationError):
            status, detail = 422, [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        else:
            status = 503
        return error_response(getattr(request.state, "request_id", uuid4().hex), status, detail, code, headers)

    for error in (SupportError, HTTPException, IdempotencyConflict, PredictionInProgress,
                  RequestValidationError, sqlite3.Error):
        app.add_exception_handler(error, handle)
