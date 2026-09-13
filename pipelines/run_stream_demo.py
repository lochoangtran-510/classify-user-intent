"""Start a paced stream through FastAPI and wait for its persisted report."""
import argparse
import json
import time

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8001")
    parser.add_argument("--mode", choices=["live", "batch"], default="batch")
    parser.add_argument("--rate", type=float, default=1)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--review-strategy", choices=["ood", "cluster20"], default="ood")
    args = parser.parse_args()
    with httpx.Client(base_url=args.api, timeout=30, trust_env=False) as client:
        response = client.post("/stream/start", json={"mode": args.mode, "rate": args.rate,
                                                    "limit": args.limit, "review_strategy": args.review_strategy})
        response.raise_for_status()
        session = response.json()["session_id"]
        print(f"Session: {session}", flush=True)
        last_bucket = -1
        while True:
            response = client.get("/stream/status")
            response.raise_for_status()
            info = response.json()
            if info.get("session_id") != session:
                raise RuntimeError("Another session replaced this demo; see the saved session directory")
            bucket = info.get("events_processed", 0) // 100
            if bucket != last_bucket or info["status"] not in {"RUNNING", "STOPPING", "FINALIZING"}:
                print(json.dumps({key: info.get(key) for key in (
                    "status", "events_processed", "review_samples_resolved", "snapshot",
                    "warm_p50_ms", "warm_p95_ms", "throughput_rps", "mlflow_run_id", "error")}), flush=True)
                last_bucket = bucket
            if info["status"] not in {"RUNNING", "STOPPING", "FINALIZING"}:
                if info["status"] == "FAILED":
                    raise RuntimeError("Demo failed; inspect API logs and saved evidence")
                return
            time.sleep(3)


if __name__ == "__main__":
    main()
