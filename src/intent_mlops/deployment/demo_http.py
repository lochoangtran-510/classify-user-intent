"""Fail-closed HTTP boundary for the online thesis demo."""
from __future__ import annotations

import hmac
import re

from fastapi import FastAPI, Request
from starlette.responses import JSONResponse, Response

READ_PATHS = {"/health", "/dashboard/state", "/dashboard/experiments", "/events",
              "/reviews", "/reviews/queue", "/models", "/models/registry", "/models/current",
              "/stream/status", "/docs", "/openapi.json"}


def permitted(method: str, path: str) -> bool:
    return (method == "GET" and path in READ_PATHS or method == "POST" and (
        path in {"/predict", "/monitoring/run"}
        or re.fullmatch(r"/reviews/[A-Za-z0-9_-]+/complete", path) is not None))


def create_demo_proxy(invoke, token: str) -> FastAPI:
    if len(token) < 32:
        raise ValueError("A demo API token of at least 32 characters is required")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def proxy(path: str, request: Request):
        expected = ("Bearer " + token).encode()
        if not hmac.compare_digest(request.headers.get("authorization", "").encode(), expected):
            return JSONResponse({"detail": "Authentication required"}, status_code=401,
                                headers={"WWW-Authenticate": "Bearer"})
        path = "/" + path
        if not permitted(request.method, path):
            return JSONResponse({"detail": "Not available in the isolated demo"}, status_code=403)
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > 32768:
                return JSONResponse({"detail": "Request too large"}, status_code=413)
        result = await invoke(request.method, path, request.url.query, bytes(body),
                              request.headers.get("idempotency-key"))
        return Response(content=result["body"], status_code=result["status"],
                        headers={"Content-Type": result["content_type"],
                                 "Cache-Control": "no-store"})

    return app
