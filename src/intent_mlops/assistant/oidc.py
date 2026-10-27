"""OIDC code/PKCE login with opaque, revocable server-side browser sessions.

Authlib verifies the provider's signed ID token. No provider tokens reach browser
storage, URLs or application sessions. Only configured issuer/subject pairs get access.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import secrets
from pathlib import Path
from time import time
from urllib.parse import parse_qs, urlsplit

import httpx2 as httpx
from authlib.integrations.base_client import OAuthError
from authlib.integrations.starlette_client import OAuth
from fastapi import Request
from joserfc.errors import JoseError
from starlette.responses import HTMLResponse, RedirectResponse

from intent_mlops.support.store import SupportError

COOKIE = "__Host-luma_session"
FLOW_COOKIE = "__Host-luma_login"
SCHEMA = """
CREATE TABLE IF NOT EXISTS luma_oidc_flows (
 token_hash TEXT PRIMARY KEY, data TEXT NOT NULL, expires_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS luma_oidc_sessions (
 token_hash TEXT PRIMARY KEY, issuer TEXT NOT NULL, subject TEXT NOT NULL,
 csrf_token TEXT NOT NULL, expires_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS luma_oidc_access_requests (
 request_id TEXT PRIMARY KEY, issuer TEXT NOT NULL, subject TEXT NOT NULL,
 expires_at REAL NOT NULL, UNIQUE(issuer, subject));
"""


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def https_url(value, *, origin=False):
    parsed = urlsplit(value)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment or (origin and parsed.path)):
        raise ValueError("OIDC URLs must be fixed HTTPS URLs; origins must have no path")
    return value


class BrowserIdentity:
    def __init__(self, path, store):
        self.path, self.store = Path(path), store
        self.config = json.loads(self.path.read_text())
        for field in ("public_origin", "issuer", "discovery_url"):
            https_url(self.config[field], origin=field == "public_origin")
        if not self.config.get("client_id"):
            raise ValueError("OIDC client_id is required")
        secret = Path(self.config["client_secret_file"]).read_text().strip()
        if not secret:
            raise ValueError("OIDC client secret is empty")
        self.lifetime = self.config.get("session_seconds", 900)
        if type(self.lifetime) is not int or not 60 <= self.lifetime <= 3600:
            raise ValueError("OIDC sessions must expire within 60–3600 seconds")
        self.principals()  # Validate before opening the application.
        self.oauth = OAuth().register(
            "identity", client_id=self.config["client_id"], client_secret=secret,
            server_metadata_url=self.config["discovery_url"],
            client_kwargs={"scope": "openid", "code_challenge_method": "S256",
                           "timeout": 10, "trust_env": False, "follow_redirects": False},
        )
        with store.connect(write=True) as c:
            c.executescript(SCHEMA)

    def principals(self):
        # Re-read only the access policy on every request: removing a subject or
        # scope takes effect even for an already-open Streamlit WebSocket/session.
        policy = json.loads(self.path.read_text())
        if any(policy.get(key) != self.config.get(key) for key in ("issuer", "client_id", "public_origin")):
            raise ValueError("Identity configuration changed; restart the application")
        principals, ids = policy.get("principals", {}), set()
        if not isinstance(principals, dict):
            raise TypeError("OIDC principal mapping must be an object")
        for subject, user in principals.items():
            if (not isinstance(subject, str) or not subject or not isinstance(user, dict)
                    or user.get("role") not in {"CUSTOMER", "AGENT", "REVIEWER", "OPERATOR"}
                    or not isinstance(user.get("id"), str) or not user["id"]
                    or not isinstance(user.get("display_name"), str) or not user["display_name"]
                    or user["id"] in ids):
                raise ValueError("Invalid or duplicate OIDC principal")
            ids.add(user["id"])
            for key in ("scopes", "owners", "departments"):
                if not isinstance(user.get(key, []), list) or not all(isinstance(v, str) for v in user.get(key, [])):
                    raise ValueError("Principal permissions must be explicit lists")
        return principals

    def principal(self, subject):
        user = self.principals().get(subject)
        if not user:
            raise SupportError(403, "Tài khoản chưa được cấp quyền sử dụng Luma")
        return {**user, **{key: user.get(key, []) for key in ("scopes", "owners", "departments")}}

    async def metadata(self):
        metadata = await self.oauth.load_server_metadata()
        if metadata.get("issuer") != self.config["issuer"]:
            raise ValueError("OIDC discovery issuer mismatch")
        for key in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
            https_url(metadata[key])
        # Do not let metadata opt us into symmetric or unsigned ID tokens.
        self.oauth.server_metadata["id_token_signing_alg_values_supported"] = ["RS256"]

    async def login(self, request):
        if request.headers.get("sec-fetch-site") == "cross-site":
            raise SupportError(403, "Hãy bắt đầu đăng nhập từ trang Luma")
        request.scope["session"] = {}
        try:
            await self.metadata()
            response = await self.oauth.authorize_redirect(
                request, self.config["public_origin"] + "/auth/callback", prompt="select_account")
        except (OAuthError, httpx.HTTPError, ValueError, KeyError) as exc:
            raise SupportError(503, "Dịch vụ đăng nhập chưa sẵn sàng") from exc
        token = secrets.token_urlsafe(32)
        with self.store.connect(write=True) as c:
            c.execute("DELETE FROM luma_oidc_flows WHERE expires_at <= ?", (time(),))
            c.execute("DELETE FROM luma_oidc_flows WHERE token_hash = ?",
                      (digest(request.cookies.get(FLOW_COOKIE, "")),))
            # Bound anonymous authorization state growth without retaining IP addresses.
            if c.execute("SELECT COUNT(*) FROM luma_oidc_flows").fetchone()[0] >= 200:
                raise SupportError(429, "Có nhiều yêu cầu đăng nhập; vui lòng thử lại")
            c.execute("INSERT INTO luma_oidc_flows VALUES (?, ?, ?)",
                      (digest(token), json.dumps(request.scope["session"]), time() + 300))
        response.set_cookie(FLOW_COOKIE, token, secure=True, httponly=True, samesite="lax", max_age=300, path="/")
        return response

    async def callback(self, request):
        cookie = request.cookies.get(FLOW_COOKIE, "")
        with self.store.connect(write=True) as c:
            row = c.execute("SELECT data FROM luma_oidc_flows WHERE token_hash = ? AND expires_at > ?",
                            (digest(cookie), time())).fetchone()
            # Atomic consumption prevents callback/code replay, including concurrent requests.
            c.execute("DELETE FROM luma_oidc_flows WHERE token_hash = ?", (digest(cookie),))
        if not cookie or not row:
            raise SupportError(401, "Phiên đăng nhập hết hạn hoặc đã được sử dụng")
        request.scope["session"] = json.loads(row[0])
        try:
            await self.metadata()
            token = await self.oauth.authorize_access_token(
                request, claims_options={"iss": {"essential": True, "value": self.config["issuer"]}}, leeway=0)
            claims = token.get("userinfo")
            if (not token.get("id_token") or not claims or not isinstance(claims.get("sub"), str)
                    or not claims["sub"] or type(claims.get("exp")) not in {int, float}
                    or not math.isfinite(claims["exp"]) or claims["exp"] <= time()):
                raise ValueError("Invalid ID token")
        except (OAuthError, JoseError, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise SupportError(401, "Không xác minh được lần đăng nhập; vui lòng thử lại") from exc
        try:
            actor = self.principal(claims["sub"])
        except SupportError:
            # Explicit, temporary onboarding only. A verified identity is not a
            # permission grant: no user/session is created until policy approval.
            if self.config.get("allow_access_requests") is not True:
                raise
            request_id = secrets.token_hex(12)
            with self.store.connect(write=True) as c:
                c.execute("DELETE FROM luma_oidc_access_requests WHERE expires_at <= ?", (time(),))
                c.execute("DELETE FROM luma_oidc_access_requests WHERE issuer = ? AND subject = ?",
                          (self.config["issuer"], claims["sub"]))
                if c.execute("SELECT COUNT(*) FROM luma_oidc_access_requests").fetchone()[0] >= 100:
                    raise SupportError(429, "Có nhiều yêu cầu cấp quyền; vui lòng thử lại") from None
                c.execute("INSERT INTO luma_oidc_access_requests VALUES (?, ?, ?, ?)",
                          (request_id, self.config["issuer"], claims["sub"], time() + 900))
            response = HTMLResponse(
                "<!doctype html><html lang='vi'><meta charset='utf-8'><title>Luma · Chờ cấp quyền</title>"
                "<h1>Đã xác minh danh tính</h1><p>Tài khoản của bạn chưa được cấp quyền sử dụng Luma.</p>"
                f"<p>Mã yêu cầu: <code>{request_id}</code></p>"
                "<p>Gửi mã này cho người quản trị trong vòng 15 phút để đối chiếu tài khoản.</p>"
                "<p>Mã này không phải mã đăng nhập và không tự cấp quyền.</p><a href='/'>Quay lại</a></html>",
                status_code=403)
            response.delete_cookie(FLOW_COOKIE, secure=True, httponly=True, samesite="lax", path="/")
            return response
        session, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
        expires = min(claims["exp"], time() + self.lifetime)
        with self.store.connect(write=True) as c:
            c.execute("INSERT INTO support_users VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE "
                      "SET display_name=excluded.display_name, role=excluded.role",
                      (actor["id"], actor["display_name"], actor["role"]))
            c.execute("DELETE FROM luma_oidc_sessions WHERE expires_at <= ? OR token_hash = ?",
                      (time(), digest(request.cookies.get(COOKIE, ""))))
            c.execute("INSERT INTO luma_oidc_sessions VALUES (?, ?, ?, ?, ?)",
                      (digest(session), self.config["issuer"], claims["sub"], csrf, expires))
        response = RedirectResponse("/staff/" if actor["role"] in {"AGENT", "OPERATOR"} else "/", status_code=303)
        response.delete_cookie(FLOW_COOKIE, secure=True, httponly=True, samesite="lax", path="/")
        response.set_cookie(COOKIE, session, secure=True, httponly=True, samesite="lax",
                            max_age=max(1, int(expires - time())), path="/")
        return response

    def authenticate(self, request, *, csrf=None):
        token = request.cookies.get(COOKIE, "")
        if not token or len(token) > 128:
            raise SupportError(401, "Vui lòng đăng nhập")
        with self.store.connect() as c:
            row = c.execute("SELECT issuer, subject, csrf_token FROM luma_oidc_sessions "
                            "WHERE token_hash = ? AND expires_at > ?", (digest(token), time())).fetchone()
        if row is None or row["issuer"] != self.config["issuer"]:
            raise SupportError(401, "Phiên đăng nhập đã hết hạn")
        actor = {**self.principal(row["subject"]), "csrf_token": row["csrf_token"]}
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            provided = request.headers.get("x-csrf-token", "") if csrf is None else csrf
            if (request.headers.get("origin") != self.config["public_origin"]
                    or not hmac.compare_digest(provided, actor["csrf_token"])):
                raise SupportError(403, "Phiên thao tác không hợp lệ. Vui lòng tải lại trang")
        return actor

    def logout(self, request, response):
        with self.store.connect(write=True) as c:
            c.execute("DELETE FROM luma_oidc_sessions WHERE token_hash = ?",
                      (digest(request.cookies.get(COOKIE, "")),))
        response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="lax", path="/")

    def install(self, app):
        @app.get("/auth/login")
        async def login(request: Request):
            return await self.login(request)

        @app.get("/auth/callback")
        async def callback(request: Request):
            return await self.callback(request)

        @app.get("/auth/staff/check")
        async def staff_check(request: Request):
            try:
                actor = self.authenticate(request)
            except SupportError as exc:
                if exc.status == 401:
                    return RedirectResponse("/auth/login", status_code=303)
                raise
            if actor["role"] not in {"AGENT", "OPERATOR"}:
                raise SupportError(403, "Tài khoản không có quyền vào khu vực nhân viên")
            return {"status": "allowed"}

        @app.get("/auth/logout", response_class=HTMLResponse)
        async def logout_form(request: Request):
            actor = self.authenticate(request)
            # CSRF is generated locally with token_urlsafe; no provider/user content in HTML.
            return ("<!doctype html><html lang='vi'><meta charset='utf-8'><title>Đăng xuất Luma</title>"
                    "<h1>Đăng xuất khỏi Luma?</h1><form action='/auth/logout' method='post'>"
                    f"<input type='hidden' name='csrf' value='{actor['csrf_token']}'>"
                    "<button>Đăng xuất</button></form><p>Tài khoản ở nhà cung cấp đăng nhập vẫn giữ nguyên.</p>"
                    "<a href='/'>Quay lại Luma</a></html>")

        @app.post("/auth/logout")
        async def logout(request: Request):
            values = parse_qs((await request.body()).decode("utf-8", errors="replace"))
            self.authenticate(request, csrf=values.get("csrf", [""])[0])
            response = RedirectResponse("/", status_code=303)
            self.logout(request, response)
            return response
