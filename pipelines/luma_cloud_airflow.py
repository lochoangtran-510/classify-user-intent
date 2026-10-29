"""Prepare isolated Airflow 3 services; no application DB or GPU credentials are mounted."""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
from pathlib import Path

from intent_mlops.assistant.operations import atomic_json
from pipelines.luma_ops import prepare_demo


def prepare(root, image, *, port=8183):
    root = Path(root).resolve()
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image):
        raise ValueError("Tested immutable Airflow image required")
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("Invalid loopback port")
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    os.umask(0o077)
    for name in ("postgres", "logs", "evidence"):
        (root / name).mkdir(mode=0o700)
    prepare_demo(root / "work")
    env = dict(line.split("=", 1) for line in (root / "work/airflow.env").read_text().splitlines())
    environment = {
        "AIRFLOW__CORE__EXECUTOR": "LocalExecutor",
        "AIRFLOW__CORE__AUTH_MANAGER": "airflow.providers.fab.auth_manager.fab_auth_manager.FabAuthManager",
        "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN": "postgresql+psycopg2://airflow:" + env["AIRFLOW_DB_PASSWORD"] + "@postgres/airflow",
        "AIRFLOW__CORE__FERNET_KEY": env["AIRFLOW_FERNET_KEY"],
        "AIRFLOW__API__SECRET_KEY": env["AIRFLOW_WEB_SECRET"],
        "AIRFLOW__API_AUTH__JWT_SECRET": secrets.token_hex(32),
        "AIRFLOW__CORE__EXECUTION_API_SERVER_URL": "http://airflow-web:8080/execution/",
        "AIRFLOW__CORE__LOAD_EXAMPLES": "false",
        "AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION": "true",
        "AIRFLOW__CORE__PARALLELISM": "2",
        "AIRFLOW__CORE__MAX_ACTIVE_TASKS_PER_DAG": "2",
        "AIRFLOW__SCHEDULER__ENABLE_HEALTH_CHECK": "true",
        "AIRFLOW__LOGGING__LOGGING_LEVEL": "WARNING",
        "AIRFLOW__CORE__TEST_CONNECTION": "Disabled",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    }
    base = {"image": image, "user": "1000:0", "pull_policy": "never", "init": True,
            "restart": "unless-stopped", "stop_grace_period": "60s",
            "logging": {"driver": "json-file", "options": {"max-size": "10m", "max-file": "3"}},
            "environment": environment, "networks": ["background"],
            "volumes": [f"{root / 'work'}:/opt/airflow/work", f"{root / 'logs'}:/opt/airflow/logs"],
            "depends_on": {"postgres": {"condition": "service_healthy"}},
            "security_opt": ["no-new-privileges:true"], "cap_drop": ["ALL"],
            "mem_limit": "1536m", "cpus": 1}
    def health(url):
        return {"test": ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen(" + repr(url) + ",timeout=3)"],
                "interval": "10s", "timeout": "5s", "retries": 24, "start_period": "30s"}
    initialized = {"airflow-init": {"condition": "service_completed_successfully"}}
    config = {"name": "luma-background", "services": {
        "postgres": {"image": "cgr.dev/chainguard/postgres@sha256:6ff491c63a3d3295e68a09c784d96f9d337a91d1bad1feeecc78da222b858817",
            "restart": "unless-stopped", "environment": {"POSTGRES_USER": "airflow",
                "POSTGRES_PASSWORD": env["AIRFLOW_DB_PASSWORD"], "POSTGRES_DB": "airflow"},
            "volumes": [f"{root / 'postgres'}:/var/lib/postgresql/data"], "networks": ["background"],
            "mem_limit": "512m", "cpus": .5,
            "healthcheck": {"test": ["CMD", "pg_isready", "-U", "airflow"], "interval": "5s", "retries": 30}},
        "airflow-init": {**base, "restart": "no", "entrypoint": ["python", "/opt/luma/init.py"],
                         "command": [], "environment": {**environment, "AIRFLOW_ADMIN_PASSWORD": env["AIRFLOW_ADMIN_PASSWORD"]}},
        "scheduler": {**base, "command": ["scheduler"], "depends_on": initialized,
                      "healthcheck": health("http://127.0.0.1:8974/health")},
        "dag-processor": {**base, "command": ["dag-processor"], "depends_on": initialized},
        "airflow-web": {**base, "command": ["api-server", "--workers", "1"],
                        "networks": ["background", "management"],
                        "ports": [f"127.0.0.1:{port}:8080"], "depends_on": initialized,
                        "healthcheck": health("http://127.0.0.1:8080/api/v2/monitor/health")},
    }, "networks": {"background": {"internal": True}, "management": {}}}
    atomic_json(root / "compose.json", config)
    marker = {"schema": "luma-airflow-cloud-v1", "image": image,
              "mode": "CPU/mock", "schedule": None, "catchup": False,
              "production_database_mounted": False, "gpu_credentials_mounted": False,
              "external_dependencies": ["private Postgres on same host"], "root": str(root)}
    atomic_json(root / "deployment.json", marker)
    return marker


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--port", type=int, default=8183)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.image, port=args.port), indent=2))
