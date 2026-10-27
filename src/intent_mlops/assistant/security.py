"""OAuth introspection adapter for a separately configured, trusted identity gateway."""
import json
import math
import os
from pathlib import Path
from time import time
from urllib.parse import urlsplit

import httpx

from intent_mlops.support.store import SupportError

LOCAL_ENVIRONMENTS = {"local", "development", "test", "ci", "support-demo", "development-compose", "live-inference-demo", "simulation"}


class IdentityGateway:
    def __init__(self, config):
        self.config = config
        self.http_transport = None
        endpoint = urlsplit(config["introspection_url"])
        if endpoint.scheme != "https" or not endpoint.hostname or endpoint.username or endpoint.fragment:
            raise ValueError("Identity introspection requires a fixed HTTPS endpoint")
        if not config.get("issuer") or not config.get("audience") or not config.get("client_id"):
            raise ValueError("Identity issuer, audience and client_id are required")
        if config.get("client_secret_file"):
            self.secret = Path(config["client_secret_file"]).read_text().strip()
        else:
            self.secret = os.environ[config["client_secret_env"]]
        if not self.secret:
            raise ValueError("Identity client secret is empty")
        if config.get("public_origin"):
            origin = urlsplit(config["public_origin"])
            if origin.scheme != "https" or not origin.netloc or origin.path or origin.query or origin.fragment:
                raise ValueError("The public origin must be an HTTPS origin without a path")
        for subject, user in config["principals"].items():
            if not subject or user["role"] not in {"CUSTOMER", "AGENT", "REVIEWER", "OPERATOR"}:
                raise ValueError("Invalid server-side principal policy")
            if any(not isinstance(user.get(k, []), list) for k in ("scopes", "owners", "departments")):
                raise ValueError("Principal scopes must be explicit lists")

    @classmethod
    def from_environment(cls, environment):
        path = os.environ.get("LUMA_GATEWAY_CONFIG")
        if path:
            gateway = cls(json.loads(Path(path).read_text()))
            if environment not in LOCAL_ENVIRONMENTS and not gateway.config.get("public_origin"):
                raise ValueError("Staging requires a fixed public_origin for browser checks")
            return gateway
        if environment not in LOCAL_ENVIRONMENTS:
            raise ValueError("Non-local environments require LUMA_GATEWAY_CONFIG; demo authentication is forbidden")
        return None

    def provision(self, store):
        with store.connect(write=True) as c:
            for user in self.config["principals"].values():
                c.execute("INSERT INTO support_users VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE SET display_name=excluded.display_name, role=excluded.role",
                          (user["id"], user["display_name"], user["role"]))

    async def authenticate(self, token):
        if not token or len(token) > 8192:
            raise SupportError(401, "Vui lòng đăng nhập qua gateway", "UNAUTHENTICATED")
        try:
            async with httpx.AsyncClient(timeout=5, follow_redirects=False, trust_env=False,
                                         transport=self.http_transport) as client:
                response = await client.post(self.config["introspection_url"], data={"token": token},
                    auth=(self.config["client_id"], self.secret))
                response.raise_for_status()
                claims = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise SupportError(503, "Gateway xác thực chưa sẵn sàng", "DEPENDENCY_UNAVAILABLE") from exc
        if not isinstance(claims, dict):
            raise SupportError(401, "Token không hợp lệ", "UNAUTHENTICATED")
        audience = claims.get("aud")
        audience = [audience] if isinstance(audience, str) else audience
        expiry = claims.get("exp")
        if (claims.get("active") is not True or claims.get("iss") != self.config["issuer"]
                or not isinstance(audience, list) or self.config["audience"] not in audience
                or type(expiry) not in {int, float} or not math.isfinite(expiry) or expiry <= time()):
            raise SupportError(401, "Token đã hết hạn hoặc không hợp lệ", "UNAUTHENTICATED")
        subject = claims.get("sub")
        if not isinstance(subject, str):
            raise SupportError(401, "Token thiếu danh tính hợp lệ", "UNAUTHENTICATED")
        user = self.config["principals"].get(subject)
        if not user:
            raise SupportError(403, "Danh tính chưa được cấp quyền", "FORBIDDEN")
        # Provider roles/email are deliberately ignored. Permissions belong to this deployment.
        return {**user, "scopes": user.get("scopes", []), "owners": user.get("owners", []),
                "departments": user.get("departments", []), "csrf_token": ""}


def core_permission(path, method):
    if path == "/health":
        return None
    if path == "/predict":
        return "inference:predict"
    if path.startswith("/reviews"):
        return "reviews:read" if method == "GET" else "reviews:write"
    if path == "/events":
        return "events:read"
    if path.startswith("/models"):
        return "models:read" if method == "GET" else "models:promote"
    if path.startswith("/stream"):
        return "stream:read" if method == "GET" else "stream:control"
    if path == "/monitoring/run":
        return "monitoring:run"
    if path in {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}:
        return "operations:read"
    if path in {"/dashboard/state", "/dashboard/experiments"}:
        return "events:read"
    return "operations:admin"
