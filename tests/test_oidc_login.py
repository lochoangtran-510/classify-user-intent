"""Cryptographically signed provider fixtures exercise the real Authlib code flow."""
import asyncio
import base64
import hashlib
import json
from pathlib import Path
from time import time
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import httpx2
import pytest
import yaml
from joserfc import jwt
from joserfc.jwk import RSAKey

from apps.assistant.main import create_assistant_app
from apps.assistant.staff_client import AssistantClient
from intent_mlops.assistant.oidc import COOKIE, FLOW_COOKIE


class Provider:
    def __init__(self):
        self.key = RSAKey.generate_key(2048, parameters={"kid": "fixture"})
        self.signing_key = self.key
        self.nonce, self.challenge = None, None
        self.subject, self.change = "customer", {}
        self.token_calls = 0

    def handle(self, request):
        if request.url.path == "/.well-known/openid-configuration":
            return httpx2.Response(200, json={"issuer": "https://identity.test",
                "authorization_endpoint": "https://identity.test/authorize", "token_endpoint": "https://identity.test/token",
                "jwks_uri": "https://identity.test/jwks", "id_token_signing_alg_values_supported": ["RS256"]})
        if request.url.path == "/jwks":
            return httpx2.Response(200, json={"keys": [self.key.as_dict(private=False)]})
        assert request.url.path == "/token"
        values = parse_qs(request.content.decode())
        verifier = values["code_verifier"][0]
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        assert challenge == self.challenge
        assert values["redirect_uri"] == ["https://luma.test/auth/callback"]
        self.token_calls += 1
        claims = {"iss": "https://identity.test", "sub": self.subject, "aud": "luma-client",
                  "iat": int(time()), "exp": int(time()) + 600, "nonce": self.nonce, **self.change}
        return httpx2.Response(200, json={"access_token": "provider-token-not-for-the-browser", "token_type": "Bearer",
                                       "id_token": jwt.encode({"alg": "RS256", "kid": "fixture"}, claims, self.signing_key)})


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.delenv("LUMA_GATEWAY_CONFIG", raising=False)
    secret = tmp_path / "secret"
    secret.write_text("fixture-only-client-secret")
    policy = {"public_origin": "https://luma.test", "issuer": "https://identity.test",
              "discovery_url": "https://identity.test/.well-known/openid-configuration",
              "client_id": "luma-client", "client_secret_file": str(secret), "session_seconds": 300,
              "principals": {
                  "customer": {"id": "customer-test", "display_name": "Customer", "role": "CUSTOMER", "scopes": []},
                  "agent": {"id": "agent-test", "display_name": "Agent", "role": "AGENT", "scopes": ["activities:read"], "owners": []}}}
    policy_path = tmp_path / "oidc.json"
    policy_path.write_text(json.dumps(policy))
    monkeypatch.setenv("LUMA_OIDC_CONFIG", str(policy_path))
    monkeypatch.setenv("SUPPORT_DEMO_LOGIN", "1")
    raw = yaml.safe_load(Path("configs/support_mock.yaml").read_text())
    raw["app"]["environment"] = "staging"
    raw["paths"] = {key: str(tmp_path / key) for key in raw["paths"]}
    config = tmp_path / "app.yaml"
    config.write_text(yaml.safe_dump(raw))
    app = create_assistant_app(config)
    provider = Provider()
    app.state.browser_identity.oauth.client_kwargs["transport"] = httpx2.MockTransport(provider.handle)
    return app, provider, policy_path, config


async def begin(client, provider):
    response = await client.get("/auth/login")
    assert response.status_code == 302, response.text
    params = parse_qs(urlsplit(response.headers["location"]).query)
    assert params["code_challenge_method"] == ["S256"]
    provider.nonce, provider.challenge = params["nonce"][0], params["code_challenge"][0]
    assert "HttpOnly" in response.headers["set-cookie"] and "Secure" in response.headers["set-cookie"]
    return "/auth/callback?" + urlencode({"code": "fixture-code", "state": params["state"][0]})


def test_login_cookie_csrf_logout_and_replay(setup):
    app, provider, _, _ = setup

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://luma.test") as client:
            assert (await client.post("/assistant/api/demo/login", json={"profile_id": "customer-test"})).status_code == 404
            assert (await client.get("/assistant/api/meta")).json()["auth_mode"] == "oidc"
            assert (await client.get("/assistant/api/me", headers={"X-Forwarded-User": "customer", "Authorization": "Bearer forged"})).status_code == 401
            callback = await begin(client, provider)
            flow_cookie = client.cookies.get(FLOW_COOKIE)
            response = await client.get(callback)
            assert response.status_code == 303, response.text
            assert "HttpOnly" in response.headers["set-cookie"] and "Secure" in response.headers["set-cookie"]
            session_cookie = client.cookies.get(COOKIE)
            me = (await client.get("/assistant/api/me")).json()
            assert me["user"]["id"] == "customer-test"
            assert "provider-token" not in response.text + json.dumps(me)
            assert (await client.get("/auth/staff/check")).status_code == 403
            assert (await client.post("/assistant/api/logout", headers={"Origin": "https://luma.test"})).status_code == 403
            assert (await client.post("/assistant/api/logout", headers={"Origin": "https://evil.test", "X-CSRF-Token": me["csrf_token"]})).status_code == 403
            assert (await client.post("/assistant/api/logout", headers={"Origin": "https://luma.test", "X-CSRF-Token": me["csrf_token"]})).status_code == 200
            # Replaying a copied cookie must not restore a revoked server-side session.
            assert (await client.get("/assistant/api/me", headers={"Cookie": f"{COOKIE}={session_cookie}"})).status_code == 401
            assert (await client.get(callback, headers={"Cookie": f"{FLOW_COOKIE}={flow_cookie}"})).status_code == 401
            assert provider.token_calls == 1
    asyncio.run(run())


@pytest.mark.parametrize("change", [{"iss": "https://evil.test"}, {"aud": "other-app"}, {"nonce": "wrong"},
                                    {"exp": 1}, {"sub": "not-approved"}, {"aud": ["luma-client", "other"], "azp": "other"}])
def test_invalid_identity_is_rejected(setup, change):
    app, provider, _, _ = setup
    provider.change = change

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://luma.test") as client:
            response = await client.get(await begin(client, provider))
            assert response.status_code in {401, 403}, response.text
            assert not client.cookies.get(COOKIE)
            assert (await client.get("/assistant/api/me")).status_code == 401
    asyncio.run(run())


def test_wrong_state_and_browser_never_reach_token_endpoint(setup):
    app, provider, _, _ = setup

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://luma.test") as client:
            callback = await begin(client, provider)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://luma.test") as other:
                assert (await other.get(callback)).status_code == 401
            assert (await client.get("/auth/callback?code=fixture&state=wrong")).status_code == 401
            assert provider.token_calls == 0
    asyncio.run(run())


def test_session_survives_restart_but_policy_removal_and_expiry_revoke_access(setup):
    app, provider, policy_path, config = setup
    provider.subject = "agent"

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://luma.test") as client:
            assert (await client.get(await begin(client, provider))).status_code == 303
            cookies = dict(client.cookies)
            restarted = create_assistant_app(config)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restarted), base_url="https://luma.test", cookies=cookies) as second:
                assert (await second.get("/auth/staff/check")).status_code == 200
                policy = json.loads(policy_path.read_text())
                original = dict(policy["principals"])
                del policy["principals"]["agent"]
                policy_path.write_text(json.dumps(policy))
                assert (await second.get("/assistant/api/me")).status_code == 403
                policy["principals"] = original
                policy_path.write_text(json.dumps(policy))
                with app.state.support_store.connect(write=True) as c:
                    c.execute("UPDATE luma_oidc_sessions SET expires_at = 0")
                assert (await second.get("/assistant/api/me")).status_code == 401
    asyncio.run(run())


def test_wrong_signature_cannot_create_session(setup):
    app, provider, _, _ = setup
    provider.signing_key = RSAKey.generate_key(2048, parameters={"kid": "fixture"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://luma.test") as client:
            response = await client.get(await begin(client, provider))
            assert response.status_code == 401
            assert not client.cookies.get(COOKIE)
    asyncio.run(run())


def test_provider_roles_are_ignored_and_logout_form_is_csrf_protected(setup):
    app, provider, _, _ = setup
    provider.change = {"role": "OPERATOR", "roles": ["admin"], "email": "admin@example.test"}

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://luma.test") as client:
            response = await client.get(await begin(client, provider))
            assert response.headers["referrer-policy"] == "no-referrer"
            me = (await client.get("/assistant/api/me")).json()
            assert me["user"]["role"] == "CUSTOMER"
            assert (await client.get("/assistant/api/operations")).status_code == 403
            assert (await client.get("/auth/logout")).status_code == 200
            assert (await client.get("/assistant/api/me")).status_code == 200
            assert (await client.post("/auth/logout", data={"csrf": "wrong"}, headers={"Origin": "https://luma.test"})).status_code == 403
            assert (await client.post("/auth/logout", data={"csrf": me["csrf_token"]}, headers={"Origin": "https://luma.test"})).status_code == 303
            assert (await client.get("/assistant/api/me")).status_code == 401
    asyncio.run(run())


def test_login_outage_and_expired_flow_fail_closed(setup):
    app, provider, _, _ = setup

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://luma.test") as client:
            assert (await client.get("/auth/login", headers={"Sec-Fetch-Site": "cross-site"})).status_code == 403
            callback = await begin(client, provider)
            with app.state.support_store.connect(write=True) as c:
                c.execute("UPDATE luma_oidc_flows SET expires_at=0")
            assert (await client.get(callback)).status_code == 401
            assert provider.token_calls == 0
            # Exercise the HTTPX2 failure class used by the actual OIDC dependency.
            app.state.browser_identity.oauth.server_metadata.clear()
            def unavailable(request):
                raise httpx2.ConnectError("private provider details")
            app.state.browser_identity.oauth.client_kwargs["transport"] = httpx2.MockTransport(unavailable)
            response = await client.get("/auth/login")
            assert response.status_code == 503 and "private provider details" not in response.text
    asyncio.run(run())


def test_staff_client_forwards_browser_session_and_csrf_to_internal_api(setup, monkeypatch):
    app, provider, _, _ = setup
    provider.subject = "agent"

    async def login():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://luma.test") as client:
            assert (await client.get(await begin(client, provider))).status_code == 303
            return client.cookies.get(COOKIE)

    session = asyncio.run(login())

    def internal_request(method, url, **kwargs):
        async def send():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), cookies=kwargs.pop("cookies", None)) as client:
                return await client.request(method, url, **kwargs)
        return asyncio.run(send())

    monkeypatch.setattr(httpx, "request", internal_request)
    staff = AssistantClient("http://assistant:8000", session_cookie=session, public_origin="https://luma.test")
    me = staff.request("GET", "/assistant/api/me")
    assert me["user"]["role"] == "AGENT"
    staff.csrf = me["csrf_token"]
    assert staff.request("POST", "/assistant/api/logout", {})["status"] == "logged_out"


@pytest.mark.parametrize("valid_signature", [True, False])
def test_access_request_requires_verified_identity_and_grants_no_access(setup, valid_signature):
    app, provider, _, _ = setup
    app.state.browser_identity.config["allow_access_requests"] = True
    provider.subject = "new-unapproved-subject"
    if not valid_signature:
        provider.signing_key = RSAKey.generate_key(2048, parameters={"kid": "fixture"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://luma.test") as client:
            callback = await begin(client, provider)
            response = await client.get(callback)
            assert response.status_code == (403 if valid_signature else 401)
            assert not client.cookies.get(COOKIE)
            assert (await client.get("/assistant/api/me")).status_code == 401
            assert provider.subject not in response.text
            with app.state.support_store.connect() as c:
                rows = c.execute("SELECT * FROM luma_oidc_access_requests").fetchall()
                assert len(rows) == int(valid_signature)
                assert c.execute("SELECT COUNT(*) FROM luma_oidc_sessions").fetchone()[0] == 0
                if rows:
                    assert rows[0]["subject"] == provider.subject
                    assert rows[0]["request_id"] in response.text
                    assert time() < rows[0]["expires_at"] <= time() + 900
            assert (await client.get(callback)).status_code == 401
    asyncio.run(run())
