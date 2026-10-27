"""Locked CPU workload: 50 warm-up + 1,000 reads at concurrency 5; no inference."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import httpx


def benchmark(base_url, output):
    with httpx.Client(base_url=base_url, timeout=10, trust_env=False) as client:
        meta = client.get("/assistant/api/meta").raise_for_status().json()
        if meta["model_backend"] != "mock" or not meta["demo_login"]:
            raise ValueError("Benchmark requires a disposable mock/demo deployment")
        session = client.post("/assistant/api/demo/login", json={"profile_id": "customer-linh"}).raise_for_status().json()
        headers = {"Authorization": "Bearer " + session["access_token"]}

        def read(_):
            start = perf_counter()
            response = client.get("/assistant/api/resources", headers=headers)
            return (perf_counter() - start) * 1000, response.status_code
        for i in range(50):
            read(i)
        started = perf_counter()
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(read, range(1000)))
        elapsed = perf_counter() - started
    times = sorted(row[0] for row in results)
    counts = {str(code): sum(status == code for _, status in results) for code in sorted({row[1] for row in results})}
    report = {"schema": "luma-cpu-baseline-v1", "mode": "mock", "workload": "GET /assistant/api/resources",
        "requests": 1000, "warmup": 50, "concurrency": 5, "p50_ms": times[math.ceil(.50 * len(times)) - 1],
        "p95_ms": times[math.ceil(.95 * len(times)) - 1], "elapsed_seconds": elapsed,
        "status_counts": counts, "client_cpu_count": os.cpu_count(), "client_platform": platform.platform(),
        "target_p95_ms": 500, "passed": times[math.ceil(.95 * len(times)) - 1] <= 500 and counts == {"200": 1000},
        "limits": "One endpoint, single-host CPU/mock; not an inference or production SLA benchmark"}
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("CPU baseline did not meet its predeclared target")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark(args.base_url, args.output)
