"""Isolated local TLS/proxy rehearsal; no external identity, cloud or inference calls.

Signed OIDC code-flow validation lives in test_oidc_login.py. This rehearsal
inserts synthetic sessions into its own DB to test the deployed proxy boundary.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sqlite3
import ssl
import subprocess
import time
from pathlib import Path

import httpx
import yaml
from streamlit.proto.BackMsg_pb2 import BackMsg
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg
from websockets.sync.client import connect

from intent_mlops.assistant.oidc import COOKIE, digest
from intent_mlops.config import PROJECT_ROOT
from pipelines.luma_vm import prepare


def rehearse(workspace, app_image, airflow_image, *, caddy_image):
    if not re.fullmatch(r"(?:[A-Za-z0-9_./:-]+@)?sha256:[a-f0-9]{64}", caddy_image):
        raise ValueError("Use an immutable, scanned Caddy image ID or repository digest")
    root = Path(workspace).resolve()
    marker = prepare(root, app_image, airflow_image, http_port=8280, staff_port=8682, airflow_port=8283)
    origin = "https://localhost:9443"
    for name in ("https/data", "https/config"):
        (root / name).mkdir(parents=True, mode=0o700)
    config_path = root / "config/application.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["app"]["environment"] = "staging"
    config_path.write_text(yaml.safe_dump(config))
    policy = json.loads((PROJECT_ROOT / "configs/oidc.example.json").read_text())
    policy.update(public_origin=origin, issuer="https://identity.test",
                  discovery_url="https://identity.test/.well-known/openid-configuration",
                  client_id="local-fixture", principals={
                      role: {"id": f"tls-{role}", "display_name": "TLS fixture", "role": role,
                             "scopes": [], "owners": [], "departments": []}
                      for role in ("CUSTOMER", "AGENT")})
    (root / "config/oidc.json").write_text(json.dumps(policy))
    secret = root / "secrets/oidc-client-secret"
    secret.touch(mode=0o600)
    secret.write_text("local-fixture-only-not-a-provider-credential")
    caddy = root / "config/Caddyfile.local"
    caddy.write_text((PROJECT_ROOT / "deploy/https/Caddyfile").read_text().replace(
        "{$LUMA_SITE} {", "{$LUMA_SITE} {\n\ttls internal", 1))
    with (root / "vm.env").open("a") as stream:
        stream.write(f"LUMA_PUBLIC_ORIGIN={origin}\nLUMA_SITE=localhost\nLUMA_HTTPS_PORT=9443\n"
                     f"LUMA_REDIRECT_PORT=9080\nLUMA_CADDY_CONFIG={caddy}\nLUMA_CADDY_IMAGE={caddy_image}\n")
    compose = ["docker", "compose", "--env-file", str(root / "vm.env"),
               "-f", str(PROJECT_ROOT / "compose.vm.yaml"),
               "-f", str(PROJECT_ROOT / "compose.vm-https.yaml")]

    def run(*args):
        result = subprocess.run([*compose, *args], capture_output=True, text=True, timeout=180, check=False)
        if result.returncode:
            with (root / "evidence/compose-errors.log").open("a") as log:
                log.write(result.stdout + result.stderr)
            raise RuntimeError(f"Compose {args[0]} failed (see private workspace); exit {result.returncode}")
        return result.stdout

    report = {"schema": "luma-https-rehearsal-v1", "project": marker["project"],
              "app_image": app_image, "caddy_image": caddy_image,
              "public_deployment": False, "external_provider_login": False,
              "inference_calls": 0, "synthetic_sessions": True, "checks": {}}
    checks = report["checks"]
    try:
        run("up", "-d", "--wait", "--wait-timeout", "120", "assistant", "staff", "https")
        certificate = root / "tls-root.crt"
        for attempt in range(15):
            try:
                certificate.write_text(run("exec", "-T", "https", "cat", "/data/caddy/pki/authorities/local/root.crt"))
                break
            except RuntimeError:
                if attempt == 14:
                    raise
                time.sleep(1)
        tls = ssl.create_default_context(cafile=str(certificate))
        with httpx.Client(base_url=origin, verify=tls, trust_env=False, timeout=10) as client:
            page = client.get("/")
            assert page.status_code == 200 and "max-age=" in page.headers["strict-transport-security"]
            checks["https_certificate_verified"] = True
            meta = client.get("/assistant/api/meta").json()
            assert meta["auth_mode"] == "oidc" and meta["model_backend"] == "mock"
            assert client.post("/assistant/api/demo/login", json={"profile_id": "agent-mai"}).status_code == 404
            assert client.get("/assistant/api/me", headers={"Authorization": "Bearer forged", "X-Forwarded-User": "AGENT"}).status_code == 401
            checks["demo_and_identity_header_bypass_blocked"] = True
            for path in ("/staff/", "/staff/_stcore/stream"):
                response = client.get(path)
                assert response.status_code == 303 and response.headers["location"] == "/auth/login"
            for path in ("/airflow/", "/dashboard/"):
                assert client.get(path).status_code == 404
            checks["anonymous_staff_and_private_admin_blocked"] = True
            assert client.post("/assistant/api/logout", content=b"x" * 65537).status_code == 413
            checks["body_limit_enforced"] = True

            sessions = {}
            with sqlite3.connect(root / "app/app.db") as db:
                for role in ("CUSTOMER", "AGENT"):
                    token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
                    sessions[role] = (token, csrf)
                    db.execute("INSERT INTO support_users VALUES (?, ?, ?)", (f"tls-{role}", "TLS fixture", role))
                    db.execute("INSERT INTO luma_oidc_sessions VALUES (?, ?, ?, ?, ?)",
                               (digest(token), policy["issuer"], role, csrf, time.time() + 600))
            customer_headers = {"Cookie": f"{COOKIE}={sessions['CUSTOMER'][0]}"}
            assert client.get("/staff/", headers=customer_headers).status_code == 403
            agent_headers = {"Cookie": f"{COOKIE}={sessions['AGENT'][0]}"}
            assert client.get("/staff/", headers=agent_headers).status_code == 200
            assert client.get("/staff/_stcore/health", headers=agent_headers).text == "ok"
            with connect("wss://localhost:9443/staff/_stcore/stream", ssl=tls, origin=origin,
                         additional_headers=agent_headers, subprotocols=["streamlit"], proxy=None,
                         open_timeout=10) as websocket:
                assert websocket.subprotocol == "streamlit"
                start = BackMsg()
                start.rerun_script.query_string = ""
                websocket.send(start.SerializeToString())
                rendered, finished = [], False
                for _ in range(200):
                    message = ForwardMsg()
                    message.ParseFromString(websocket.recv(timeout=20))
                    if message.HasField("delta") and message.delta.HasField("new_element"):
                        element = message.delta.new_element
                        assert not element.HasField("exception"), "Staff application raised an exception"
                        if element.HasField("markdown"):
                            rendered.append(element.markdown.body)
                    if message.HasField("script_finished"):
                        finished = True
                        break
                assert finished and any("TLS fixture" in value for value in rendered)
            checks["staff_role_and_websocket_proxy"] = True
            checks["staff_cookie_reaches_internal_api_and_renders_actor"] = True
            run("restart", "assistant")
            run("up", "-d", "--wait", "--wait-timeout", "120", "assistant")
            assert client.get("/assistant/api/me", headers=agent_headers).status_code == 200
            checks["session_survives_container_restart"] = True
            assert client.post("/assistant/api/logout", headers={**agent_headers, "Origin": origin}).status_code == 403
            assert client.post("/assistant/api/logout", headers={**agent_headers, "Origin": origin,
                "X-CSRF-Token": sessions["AGENT"][1]}).status_code == 200
            assert client.get("/assistant/api/me", headers=agent_headers).status_code == 401
            assert client.get("/staff/", headers=agent_headers).status_code == 303
            checks["csrf_logout_and_copied_cookie_revocation"] = True
    finally:
        run("down", "--timeout", "20")
        checks["containers_removed"] = not run("ps", "-aq").strip()
        (root / "evidence/https.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--app-image", required=True)
    parser.add_argument("--airflow-image", required=True)
    parser.add_argument("--caddy-image", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(rehearse(args.workspace, args.app_image, args.airflow_image,
                             caddy_image=args.caddy_image), indent=2))


if __name__ == "__main__":
    main()
