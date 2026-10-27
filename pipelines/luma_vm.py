"""Prepare an isolated, CPU/mock rehearsal of the single-VM deployment."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import yaml

from intent_mlops.assistant.operations import atomic_json, restore_database
from intent_mlops.config import PROJECT_ROOT
from pipelines.luma_ops import prepare_demo


def prepare(workspace, app_image, airflow_image, *, http_port=8180, staff_port=8582,
            airflow_port=8183):
    root = Path(workspace).resolve()
    # Values are written to a Compose env file; reject interpolation/control characters.
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(root)):
        raise ValueError("Workspace requires an absolute path without spaces or env syntax")
    for image in (app_image, airflow_image):
        if not re.fullmatch(r"(?:[A-Za-z0-9_./:-]+@)?sha256:[a-f0-9]{64}", image):
            raise ValueError("Use immutable image IDs or repository digests")
    ports = (http_port, staff_port, airflow_port)
    if len(set(ports)) != 3 or any(type(p) is not int or not 1024 <= p <= 65535 for p in ports):
        raise ValueError("Choose three distinct unprivileged ports")
    # Never reuse another application/DB directory, even if it appears empty.
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    for directory in ("app", "config", "secrets", "postgres", "airflow/logs", "backups", "evidence"):
        (root / directory).mkdir(parents=True, mode=0o700)
    prepare_demo(root / "airflow/work")
    restore_database(root / "airflow/work/snapshots/demo.db", root / "app/app.db")
    config = yaml.safe_load((PROJECT_ROOT / "configs/assistant_staging.example.yaml").read_text())
    config["app"] = {"name": "Luma VM rehearsal (CPU/mock)", "environment": "support-demo"}
    (root / "config/application.yaml").write_text(yaml.safe_dump(config))
    # The base Compose fails closed with this empty gateway secret. Only the explicit
    # rehearsal overlay disables the gateway. Do not turn these into production credentials.
    policy = json.loads((PROJECT_ROOT / "configs/gateway_policy.example.json").read_text())
    atomic_json(root / "config/gateway.json", policy)
    (root / "secrets/gateway-client-secret").touch(mode=0o600)
    secret_lines = [line for line in (root / "airflow/work/airflow.env").read_text().splitlines()
                    if line.startswith("AIRFLOW_")]
    project = "luma-vm-" + os.urandom(6).hex()
    values = {"COMPOSE_PROJECT_NAME": project, "LUMA_VM_ROOT": str(root),
              "LOCAL_UID": os.getuid(), "LOCAL_GID": os.getgid(),
              "LUMA_APP_IMAGE": app_image, "LUMA_AIRFLOW_IMAGE": airflow_image,
              "LUMA_HTTP_PORT": http_port, "LUMA_STAFF_PORT": staff_port,
              "LUMA_AIRFLOW_PORT": airflow_port,
              "LUMA_STAFF_PUBLIC_URL": f"http://127.0.0.1:{staff_port}",
              "LUMA_DASHBOARD_PUBLIC_URL": "https://dashboard.example.invalid"}
    fd = os.open(root / "vm.env", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write("\n".join([*(f"{k}={v}" for k, v in values.items()), *secret_lines]) + "\n")
    marker = {"schema": "luma-vm-rehearsal-v1", "mode": "mock", "cloud_resources": False,
              "workspace": str(root), "project": project, "http_port": http_port,
              "app_image": app_image, "airflow_image": airflow_image}
    atomic_json(root / "rehearsal.json", marker)
    return marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--app-image", required=True)
    parser.add_argument("--airflow-image", required=True)
    parser.add_argument("--http-port", type=int, default=8180)
    parser.add_argument("--staff-port", type=int, default=8582)
    parser.add_argument("--airflow-port", type=int, default=8183)
    args = parser.parse_args()
    print(json.dumps(prepare(args.workspace, args.app_image, args.airflow_image,
                             http_port=args.http_port, staff_port=args.staff_port,
                             airflow_port=args.airflow_port), indent=2))


if __name__ == "__main__":
    main()
