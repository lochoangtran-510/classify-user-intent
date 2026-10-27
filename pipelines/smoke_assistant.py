"""CPU-only HTTP smoke for the exact built image. No model/cloud credentials."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import uuid4

import httpx


def smoke(base_url, output=None):
    with httpx.Client(base_url=base_url, timeout=20) as client:
        meta = client.get("/assistant/api/meta").raise_for_status().json()
        if meta["model_backend"] != "mock" or not meta["demo_login"]:
            raise RuntimeError("Assistant smoke requires an isolated mock/demo backend")
        domains = meta["catalog"]["domains"]
        assert len(domains) == 10 and sum(len(d["capabilities"]) for d in domains) == 30
        assert meta["catalog"]["model_reference_label_count"] == 117
        session = client.post("/assistant/api/demo/login", json={"profile_id": "customer-linh"}).raise_for_status().json()
        customer = {"Authorization": "Bearer " + session["access_token"]}
        prefix = uuid4().hex

        def intake(text, suffix):
            return client.post("/assistant/api/requests", headers={**customer, "Idempotency-Key": prefix + suffix}, json={"text": text}).raise_for_status().json()

        request = intake("Please remind me to call the dentist.", "request")
        payload = {"request_id": request["id"], "kind": "reminder", "parameters": {
            "title": "Call dentist", "due_at": "2099-11-01T09:00:00+07:00"}, "confirmed": True}
        headers = {**customer, "Idempotency-Key": prefix + "activity"}
        original = client.post("/assistant/api/activities", headers=headers, json=payload).raise_for_status().json()
        assert client.post("/assistant/api/activities", headers=headers, json=payload).raise_for_status().json() == original
        assert client.get("/assistant/api/activities?limit=1", headers=customer).raise_for_status().json()["total"] >= 1
        distance_request = intake("What is the distance between demo locations?", "distance")
        assert distance_request["routing"]["flow"] == "distance"
        distance = client.post("/assistant/api/activities", headers={**customer, "Idempotency-Key": prefix + "distance-action"}, json={
            "request_id": distance_request["id"], "kind": "distance", "parameters": {"origin_id": "office-may", "destination_id": "central-station"}}).raise_for_status().json()
        assert distance["result"]["distance_km"] == 8.5
        repeat_request = intake("Repeat the last information.", "repeat")
        assert repeat_request["routing"]["flow"] == "repeat"
        repeat_payload = {"request_id": repeat_request["id"], "kind": "repeat", "parameters": {"activity_id": original["id"]}}
        repeat_headers = {**customer, "Idempotency-Key": prefix + "repeat-action"}
        repeated = client.post("/assistant/api/activities", headers=repeat_headers, json=repeat_payload).raise_for_status().json()
        assert repeated["result"]["source_result"] == original["result"]
        assert client.post("/assistant/api/activities", headers=repeat_headers, json=repeat_payload).raise_for_status().json() == repeated
        assert client.get("/assistant/api/activities/" + original["id"], headers=customer).raise_for_status().json() == original
        manual = intake("Connect a crypto wallet.", "manual")
        assert manual["routing"]["kind"] == "REJECTED"
        ticket = client.post("/support/api/tickets", headers={**customer, "Idempotency-Key": prefix + "ticket"}, json={
            "request_id": manual["id"], "flow": "manual", "note": "Please help", "confirmed": True}).raise_for_status().json()
        agent_session = client.post("/assistant/api/demo/login", json={"profile_id": "agent-mai"}).raise_for_status().json()
        agent = {"Authorization": "Bearer " + agent_session["access_token"]}
        path = "/support/api/tickets/" + ticket["id"]
        claimed = client.post(path + "/claim", headers=agent, json={"version": 1}).raise_for_status().json()
        assert claimed["assignee_id"] == "agent-mai"
        updated = client.post(path + "/status", headers=agent, json={"version": claimed["version"], "status": "IN_PROGRESS", "note": "Checking demo request"}).raise_for_status().json()
        proposal_payload = {"version": updated["version"], "intent": "report_lost_card", "reason": "Customer clarification"}
        proposal_headers = {**agent, "Idempotency-Key": prefix + "proposal"}
        proposed = client.post(path + "/classification", headers=proposal_headers, json=proposal_payload).raise_for_status().json()
        assert proposed["proposal"]["status"] == "PENDING_REVIEW"
        assert client.post(path + "/classification", headers=proposal_headers, json=proposal_payload).raise_for_status().json() == proposed
        other_session = client.post("/assistant/api/demo/login", json={"profile_id": "customer-minh"}).raise_for_status().json()
        other = {"Authorization": "Bearer " + other_session["access_token"]}
        assert client.get("/assistant/api/activities/" + original["id"], headers=other).status_code == 404
        assert client.get(path, headers=other).status_code == 404
        assert client.get("/ready").raise_for_status().json()["manual"] is True
        report = {"status": "passed", "mode": "mock", "domains": 10, "handlers": 30,
                  "reference_labels": 117, "checks": ["intake", "activity_receipt_retry", "pagination",
                  "distance_demo", "repeat_without_reexecution", "repeat_receipt_retry", "manual_ticket", "assignment", "status", "proposal_receipt_retry", "ownership", "readiness"]}
        if output:
            directory = Path(output)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "assistant-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
            schema = client.get("/openapi.json").raise_for_status().json()
            (directory / "assistant-openapi.json").write_text(json.dumps(schema, indent=2) + "\n")
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output")
    args = parser.parse_args()
    print(json.dumps(smoke(args.base_url, args.output), indent=2))
