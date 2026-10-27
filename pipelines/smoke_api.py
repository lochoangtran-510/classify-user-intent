"""Exercise an isolated mock API over HTTP, using only the standard library."""

from __future__ import annotations

import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4


def smoke(base_url: str) -> None:
    def request(path: str, payload: dict | None = None, *, key: str | None = None):
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"}
        if key is not None:
            headers["Idempotency-Key"] = key
        req = Request(
            base_url.rstrip("/") + path,
            data=data,
            headers=headers,
        )
        with urlopen(req, timeout=10) as response:
            return json.load(response)

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise RuntimeError(message)

    health = request("/health")
    require(
        health.get("status") == "ok"
        and health.get("model_backend") == "mock"
        and health.get("environment") == "ci",
        "Smoke test requires a healthy mock API in the ci environment",
    )
    known = request("/predict", {"text": "Please cancel my transfer"})
    key = uuid4().hex
    payload = {"text": "Connect a crypto wallet"}
    unknown = request("/predict", payload, key=key)
    require(request("/predict", payload, key=key) == unknown, "Retry changed prediction result")
    try:
        request("/predict", {"text": "different input"}, key=key)
    except HTTPError as exc:
        require(exc.code == 409, f"Key conflict returned HTTP {exc.code}")
    else:
        raise RuntimeError("Key reused with different input was accepted")
    require(not known["ood"] and unknown["ood"], "Mock OOD decisions differ")
    for event in (known, unknown):
        require(event["model_version"] == health["model_version"], "Model version differs")
        require(event["schema_version"] == "ci-schema-v1", "Schema version differs")
        require(bool(event["probabilities"]), "Prediction probabilities missing")

    events = {event["event_id"]: event for event in request("/events")}
    require(known["event_id"] in events and unknown["event_id"] in events, "Events missing")
    reviews = request("/reviews")
    queued = [review for review in reviews if review["event_id"] == unknown["event_id"]]
    require(len(queued) == 1 and queued[0]["status"] == "PENDING", "OOD review missing")
    require(events[unknown["event_id"]]["review_status"] == "QUEUED", "Event not queued")
    require(
        all(review["event_id"] != known["event_id"] for review in reviews),
        "Known event unexpectedly queued",
    )
    request(f"/reviews/{unknown['event_id']}/complete", {"label": "crypto_wallet"})
    require(request("/predict", payload, key=key) == unknown, "Review changed replayed prediction")
    completed = next(
        review for review in request("/reviews") if review["event_id"] == unknown["event_id"]
    )
    require(
        completed["status"] == "REVIEWED" and completed["human_label"] == "crypto_wallet",
        "Review completion was not persisted",
    )
    try:
        request("/predict", {"text": ""})
    except HTTPError as exc:
        require(exc.code == 422, f"Invalid input returned HTTP {exc.code}")
    else:
        raise RuntimeError("Empty input was accepted")
    print("PASS: mock health, prediction, event persistence, OOD queue, review, retry, input validation")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    smoke(parser.parse_args().base_url)


if __name__ == "__main__":
    main()
