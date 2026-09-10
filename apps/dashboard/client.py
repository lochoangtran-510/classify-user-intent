"""HTTP boundary shared by Streamlit pages; no direct database or model mutations."""
from __future__ import annotations

import os
from typing import Any

import httpx


class DashboardAPIError(RuntimeError):
    pass


def api_url() -> str:
    return os.environ.get("INTENT_API_URL", "http://127.0.0.1:8001").rstrip("/")


def request_api(method: str, path: str, payload: dict | None = None) -> Any:
    try:
        response = httpx.request(method, api_url() + path, json=payload,
                                timeout=600 if path == "/predict" else 90 if method == "POST" else 10,
                                trust_env=False)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", "Yêu cầu không được chấp nhận")
        except ValueError:
            detail = "Yêu cầu không được chấp nhận"
        raise DashboardAPIError(f"API {exc.response.status_code}: {detail}") from exc
    except (httpx.RequestError, ValueError) as exc:
        raise DashboardAPIError("Không kết nối được FastAPI. Kiểm tra dịch vụ và INTENT_API_URL.") from exc
