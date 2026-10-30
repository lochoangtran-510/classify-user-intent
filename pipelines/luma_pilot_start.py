"""Start one bounded pilot session only after reserving its gross cost locally."""
import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from intent_mlops.assistant.operations import atomic_json
from intent_mlops.deployment.cloud_guard import budget_check
from intent_mlops.orchestration.local_jobs import job_lock


def start(policy, record_path, *, gcloud="gcloud", seconds=None):
    if seconds is None:
        seconds = policy["max_session_seconds"]
    record_path = Path(record_path)
    with job_lock(str(record_path) + ".lock"):
        record = json.loads(record_path.read_text())
        check = budget_check(policy, record, seconds=seconds)
        base = [gcloud, "compute", "instances"]
        flags = ["--project=" + policy["project"], "--zone=" + policy["zone"]]
        vm = json.loads(subprocess.run([*base, "describe", policy["instance"], *flags,
                                       "--format=json"], check=True, capture_output=True, text=True).stdout)
        s = vm["scheduling"]
        if (vm["status"] != "TERMINATED" or s["automaticRestart"]
                or s["instanceTerminationAction"] != "STOP"
                or int(s["maxRunDuration"]["seconds"]) != seconds):
            raise ValueError("VM must be stopped with the exact authorized STOP duration")
        reservation = {"created_at": datetime.now(UTC).isoformat(), "seconds": seconds,
                       "reserved_cost": record["vm_hourly_cost"] * seconds / 3600 + record["session_other_cost"],
                       "status": "start_requested"}
        record["spent"] += reservation["reserved_cost"]
        record["vm_hours_used"] += seconds / 3600
        record.setdefault("reservations", []).append(reservation)
        # Preserve the reservation even if the API times out. Inspect cloud state before retry.
        atomic_json(record_path, record)
        subprocess.run([*base, "start", policy["instance"], *flags, "--quiet"], check=True)
        current = json.loads(subprocess.run([*base, "describe", policy["instance"], *flags,
                                            "--format=json"], check=True, capture_output=True, text=True).stdout)
        return {"budget": check, "status": current["status"], "started_at": current["lastStartTimestamp"],
                "public_ipv4": current["networkInterfaces"][0]["accessConfigs"][0]["natIP"],
                "stop_after_seconds": seconds, "actual_bill_verified": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cost-record", type=Path, required=True)
    parser.add_argument("--gcloud", default="gcloud")
    args = parser.parse_args()
    print(json.dumps(start(json.loads(Path("configs/gcp_pilot.json").read_text()), args.cost_record,
                           gcloud=args.gcloud), indent=2))
