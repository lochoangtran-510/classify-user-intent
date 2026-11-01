"""Ephemeral, bounded M7 parity run. Never deploy or promote this application.

Run through `timeout --signal=TERM --kill-after=30 1080 .venv/bin/modal run
deploy/modal_m7.py --plan ... --output ...`. Image build is inside this wall limit.
The plan reserves another 720 seconds for a remote call after client loss.
"""
from __future__ import annotations

import fcntl
import json
import signal
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import modal


def install_extraction_fix():
    from intent_mlops.inference.vllm_compat import apply_installed_patch

    apply_installed_patch()


app = modal.App("luma-m7-vllm-parity")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.32.0", "vllm-bnb-plugin==0.0.3", "bitsandbytes==0.48.2",
                 "torch==2.13.0", "transformers==5.19.0")
    .env({"HF_HOME": "/model-cache", "HF_HUB_OFFLINE": "1",
          "TOKENIZERS_PARALLELISM": "false", "VLLM_USE_V2_MODEL_RUNNER": "0",
          "VLLM_NO_USAGE_STATS": "1"})
    .add_local_python_source("intent_mlops", copy=True)
    .run_function(install_extraction_fix)
)
state = modal.Volume.from_name("intent-cycle3046-state", create_if_missing=False)
cache = modal.Volume.from_name("intent-v0-hf-cache", create_if_missing=False)


@app.function(image=image, gpu="T4", cpu=(2, 2), memory=(8192, 8192),
              min_containers=0, buffer_containers=0, max_containers=1,
              scaledown_window=2, timeout=600, startup_timeout=120, retries=0,
              single_use_containers=True,
              volumes={"/cycle-state": state.with_mount_options(read_only=True),
                       "/model-cache": cache.with_mount_options(read_only=True)})
def candidate(plan: dict):
    import importlib.metadata
    import traceback

    import torch

    from intent_mlops.inference.vllm_probe import VllmProbeRuntime

    started = time.monotonic()
    report = {"status": "running", "rows": [], "started_at": datetime.now(UTC).isoformat(),
              "packages": {name: importlib.metadata.version(name) for name in
                           ("vllm", "vllm-bnb-plugin", "bitsandbytes", "transformers", "torch")}}
    try:
        if plan["manifest_sha256"] != "7a979b7af412c5145d82a3605571b576a9a89554495815872da9b290bba5f775":
            raise ValueError("Unexpected experiment model")
        if "T4" not in torch.cuda.get_device_name():
            raise ValueError("Unexpected GPU")
        report["gpu"] = torch.cuda.get_device_name()
        runtime = VllmProbeRuntime(Path("/cycle-state/serving/candidate-auto-807e6fe469bb45b3"))
        if runtime.manifest_sha256 != plan["manifest_sha256"]:
            raise ValueError("Frozen bundle identity mismatch")
        for sample in plan["samples"]:
            if time.monotonic() - started > 540:
                raise TimeoutError("Candidate dispatch window exhausted")
            raw = runtime.predict(sample["text"])
            row = {"id": sample["id"], "status": "ok", "raw": raw}
            report["rows"].append(row)
            print("M7_ROW " + json.dumps(row), flush=True)
        report["status"] = "completed"
    except Exception as exc:  # noqa: BLE001 -- preserve a failed capability probe
        report.update(status="stopped_capability_failure", error_type=type(exc).__name__,
                      # GPU runtime errors have no user credentials. Retain a bounded
                      # diagnostic for review, not process environment or customer data.
                      error_message=str(exc)[:1500], traceback=traceback.format_exc()[-6000:])
    report.update(elapsed_seconds=time.monotonic() - started,
                  completed_at=datetime.now(UTC).isoformat(),
                  parent_process_peak_allocated_vram_bytes=torch.cuda.max_memory_allocated())
    return report


def modal_json(*args):
    result = subprocess.run([".venv/bin/modal", *args, "--json"],
                            capture_output=True, text=True, check=True, timeout=40)
    return json.loads(result.stdout)


def idle_apps(wait_for: str = ""):
    # Method stats can reach zero while the class service container remains
    # warm. Use the application inventory as the pool boundary as well.
    deadline = time.monotonic() + 120
    while True:
        apps = modal_json("app", "list")
        busy = [a for a in apps if a["app_id"] != app.app_id and int(a["tasks"]) != 0]
        if not busy:
            return apps
        if not wait_for or any(a["description"] != wait_for for a in busy):
            raise RuntimeError("Another Modal pool is active")
        if time.monotonic() >= deadline:
            raise TimeoutError("Baseline application did not scale to zero")
        time.sleep(5)


@app.local_entrypoint()
def main(plan: str, output: str, baseline_report: str = ""):
    from intent_mlops.assistant.operations import atomic_json, sha256
    from pipelines.luma_m7 import compare, decision, validate_plan

    def terminate(_signum, _frame):
        raise TimeoutError("Whole-session client deadline")

    signal.signal(signal.SIGTERM, terminate)
    plan_path, output_path = Path(plan), Path(output)
    locked = json.loads(plan_path.read_text())
    manifest = Path("configs/assistant_modal_manifest.json")
    estimate = validate_plan(locked, manifest)
    output_path.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    with Path("outputs/m7-20261030/session.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = {"schema": "luma-m7-run-v1", "status": "running",
                  "started_at": datetime.now(UTC).isoformat(), "plan_sha256": sha256(plan_path),
                  "source_sha256": {p: sha256(p) for p in (
                      "deploy/modal_m7.py", "pipelines/luma_m7.py",
                      "src/intent_mlops/inference/vllm_probe.py",
                      "src/intent_mlops/inference/vllm_compat.py",
                      "src/intent_mlops/inference/qwen_runtime.py")},
                  "conservative_estimate_usd": estimate, "baseline": [],
                  "candidate": None, "benchmark_executed": False}
        atomic_json(output_path / "report.json", report)
        try:
            report["apps_before"] = idle_apps()
            billing = modal_json("billing", "summary", "--for", locked["credit"]["period"])
            report["billing_before"] = billing
            # Use gross metered cost conservatively, including other apps/storage.
            if float(billing["metered_cost"]) + 1 > locked["credit"]["workspace_stop_usd"]:
                raise ValueError("Workspace budget exhausted")
            if baseline_report:
                prior_path = Path(baseline_report)
                prior = json.loads(prior_path.read_text())
                if ((prior["plan_sha256"] != sha256(plan_path)
                         and (prior["plan_sha256"] != locked.get("reuse_baseline_plan_sha256")
                              or sha256(prior_path) != locked.get("reuse_baseline_report_sha256")))
                        or prior.get("candidate") is not None
                        or prior["status"] == "running"
                        or (datetime.now(UTC) - datetime.fromisoformat(
                            prior["started_at"])).total_seconds() > 1800):
                    raise ValueError("Invalid baseline reuse")
                report["baseline"] = prior["baseline"]
                if not compare(locked, report["baseline"], report["baseline"], manifest)["passed"]:
                    raise ValueError("Incomplete baseline")
                report["baseline_reused_from"] = str(prior_path)
                report["baseline_report_sha256"] = sha256(prior_path)
            else:
                remote = modal.Cls.from_name(locked["baseline_app"], "V0Classifier",
                                             environment_name="main")()
                baseline_started = time.monotonic()
                for sample in locked["samples"]:
                    if time.monotonic() - baseline_started > locked["max_baseline_seconds"] - 120:
                        raise TimeoutError("Baseline dispatch window exhausted")
                    call_started = time.monotonic()
                    call = remote.predict.spawn(sample["text"])
                    try:
                        raw = call.get(timeout=120)
                    except Exception:
                        call.cancel(terminate_containers=True)
                        raise
                    decision(raw, manifest)
                    report["baseline"].append({"id": sample["id"], "status": "ok", "raw": raw,
                                               "round_trip_ms": (time.monotonic() - call_started) * 1000})
                    atomic_json(output_path / "report.json", report)
            report["apps_between"] = idle_apps(wait_for=locked["baseline_app"])
            atomic_json(output_path / "report.json", report)
            call = candidate.spawn(locked)
            try:
                report["candidate"] = call.get(timeout=720)
            except Exception:
                call.cancel(terminate_containers=True)
                raise
            candidate_report = report["candidate"]
            report["parity"] = compare(locked, report["baseline"],
                                       candidate_report["rows"], manifest)
            report["status"] = (
                "candidate_incomplete_keep_current_runtime"
                if candidate_report["status"] != "completed"
                else "parity_passed" if report["parity"]["passed"]
                else "no_go_keep_current_runtime")
        except Exception as exc:  # noqa: BLE001 -- stop and persist, never retry a paid run
            report.update(status="stopped", error_type=type(exc).__name__,
                          error_message=str(exc)[:1500])
        finally:
            report.update(completed_at=datetime.now(UTC).isoformat(),
                          measured_client_seconds=time.monotonic() - started)
            atomic_json(output_path / "report.json", report)
        print(json.dumps({"status": report["status"], "baseline_count": len(report["baseline"]),
                          "candidate_status": (report["candidate"] or {}).get("status"),
                          "report": str(output_path / "report.json")}))
