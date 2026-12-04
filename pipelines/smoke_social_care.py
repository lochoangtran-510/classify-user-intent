from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import httpx


def run_smoke(base_url: str, *, admin_email: str = "mlops@luma.vn", admin_password: str = "luma-admin") -> dict[str, Any]:
    url = base_url.rstrip("/")
    report: dict[str, Any] = {"base_url": url, "checks": []}
    with httpx.Client(base_url=url, timeout=30.0) as client:
        # 1. Health & Prometheus /metrics
        health = client.get("/api/health")
        health.raise_for_status()
        h_data = health.json()
        assert h_data["status"] == "ok", f"Unexpected health payload: {h_data}"
        report["checks"].append("health_ok")

        metrics = client.get("/metrics")
        metrics.raise_for_status()
        assert "luma_social_care_requests_total" in metrics.text
        report["checks"].append("prometheus_metrics_ok")

        # 2. Public storefront APIs (posts, comment, booking)
        posts = client.get("/api/posts?channel=public_comment")
        posts.raise_for_status()
        assert len(posts.json().get("posts", [])) == 4
        report["checks"].append("posts_ok")

        comment = client.post(
            "/api/comments",
            json={
                "text": "Hành lý xách tay đi Đà Nẵng được mang tối đa mấy kg?",
                "author_name": "Smoke Tester",
                "channel": "public_comment",
            },
        )
        comment.raise_for_status()
        assert comment.json()["comment"]["action_type"] == "AUTO_REPLY"
        report["checks"].append("bilingual_comment_ok")

        booking = client.post(
            "/api/bookings",
            json={
                "customer_name": "Smoke Tester",
                "kind": "restaurant",
                "title": "Smoke Test Bistro",
                "price": "300.000đ",
            },
        )
        booking.raise_for_status()
        assert booking.json()["booking"]["booking_id"].startswith("BK-")
        report["checks"].append("booking_persisted_ok")

        # 3. RBAC enforcement check (when enabled)
        rbac_enforced = bool(h_data.get("rbac", {}).get("enforced"))
        report["rbac_enforced"] = rbac_enforced
        if rbac_enforced:
            unauth = client.get("/api/tickets")
            assert unauth.status_code == 401, f"Expected 401 for unauth /api/tickets, got {unauth.status_code}"
            report["checks"].append("rbac_blocks_unauthenticated")

            login = client.post(
                "/api/auth/login",
                json={"email": admin_email, "password": admin_password},
            )
            login.raise_for_status()
            assert login.json()["authenticated"] is True
            report["checks"].append("rbac_admin_login_ok")

        obs = client.get("/api/mlops/observability")
        obs.raise_for_status()
        assert obs.json()["total_requests"] >= 1
        report["checks"].append("observability_ok")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test the Luma Social Care demo HTTP service.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--admin-email", default="mlops@luma.vn")
    parser.add_argument("--admin-password", default="luma-admin")
    args = parser.parse_args()
    result = run_smoke(
        args.base_url,
        admin_email=args.admin_email,
        admin_password=args.admin_password,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
