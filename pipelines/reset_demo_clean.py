"""One-command clean reset for Luma Social Care Demo (Web DB + optional MLflow clean v1..v10).

Usage:
  # Fast reset (Web DB + rollback MLflow @champion -> V6, keeps MLflow run history):
  .venv/bin/python pipelines/reset_demo_clean.py

  # Full clean reset (also restores MLflow DB to clean v1..v10 baseline + clears temp runs,
  # while keeping runtime/social_care/kaggle_cache so V6 adapter is not re-downloaded):
  .venv/bin/python pipelines/reset_demo_clean.py --reset-mlflow
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from intent_mlops.social_care.engine import SocialCareEngine

DEFAULT_MLFLOW_DB = PROJECT_ROOT / "runtime" / "mlflow.db"
DEFAULT_MLFLOW_BACKUP = PROJECT_ROOT / "runtime" / "mlflow.db.clean-v10"
DEFAULT_PROGRESS_FILE = PROJECT_ROOT / "runtime" / "social_care" / "live_retrain_status.json"
DEFAULT_KAGGLE_RUNS_DIR = PROJECT_ROOT / "runtime" / "social_care" / "kaggle_runs"
DEFAULT_COMPOSE_FILE = PROJECT_ROOT / "compose.demo.yaml"


def _run(cmd: list[str]) -> None:
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), text=True, capture_output=True, check=False)
    if res.returncode != 0:
        msg = (res.stderr or res.stdout).strip() or f"Command failed: {' '.join(cmd)}"
        raise RuntimeError(msg)


def _enable_wal(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
    finally:
        conn.close()


def _wait_health(base_url: str, timeout_sec: int = 60) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{base_url.rstrip('/')}/api/health", timeout=3.0)
            if resp.status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(1.5)
    return False


def _reset_via_http(base_url: str, admin_email: str, admin_password: str) -> dict:
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=60.0) as client:
        login = client.post(
            "/api/auth/login",
            json={"email": admin_email, "password": admin_password},
        )
        login.raise_for_status()
        reset = client.post("/api/demo/reset")
        reset.raise_for_status()
        return reset.json()


def reset_demo_clean(
    *,
    reset_mlflow: bool = False,
    clear_kaggle_runs: bool = False,
    base_url: str = "http://127.0.0.1:8010",
    admin_email: str = "mlops@luma.vn",
    admin_password: str = "luma-admin",
    mlflow_db: Path = DEFAULT_MLFLOW_DB,
    mlflow_backup: Path = DEFAULT_MLFLOW_BACKUP,
    compose_file: Path = DEFAULT_COMPOSE_FILE,
) -> None:
    if reset_mlflow:
        if not mlflow_backup.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy file backup MLflow sạch tại {mlflow_backup}. "
                "Hãy tạo trước bằng: cp runtime/mlflow.db runtime/mlflow.db.clean-v10"
            )
        print("1/4 Đang tạm dừng container mlflow & social-care để khôi phục MLflow sạch...", flush=True)
        _run(["docker", "compose", "-f", str(compose_file), "stop", "mlflow", "social-care"])

        print(f"2/4 Khôi phục {mlflow_db.name} từ bản gốc sạch ({mlflow_backup.name}, v1..v10)...", flush=True)
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{mlflow_db}{suffix}")
            if sidecar.is_file():
                sidecar.unlink()
        shutil.copy2(mlflow_backup, mlflow_db)
        _enable_wal(mlflow_db)

        if DEFAULT_PROGRESS_FILE.is_file():
            DEFAULT_PROGRESS_FILE.unlink()
        if clear_kaggle_runs and DEFAULT_KAGGLE_RUNS_DIR.is_dir():
            shutil.rmtree(DEFAULT_KAGGLE_RUNS_DIR)
            print("    ✓ Đã dọn thư mục tạm runtime/social_care/kaggle_runs (giữ nguyên kaggle_cache V6).", flush=True)

        print("3/4 Khởi động lại container mlflow & social-care...", flush=True)
        _run(["docker", "compose", "-f", str(compose_file), "start", "mlflow", "social-care"])
        if not _wait_health(base_url, timeout_sec=60):
            raise RuntimeError(f"Container social-care không kịp sẵn sàng tại {base_url}")
    else:
        if DEFAULT_PROGRESS_FILE.is_file():
            DEFAULT_PROGRESS_FILE.unlink()
        if clear_kaggle_runs and DEFAULT_KAGGLE_RUNS_DIR.is_dir():
            shutil.rmtree(DEFAULT_KAGGLE_RUNS_DIR)
            print("✓ Đã dọn thư mục tạm runtime/social_care/kaggle_runs (giữ nguyên kaggle_cache V6).", flush=True)

    step_prefix = "4/4" if reset_mlflow else "1/1"
    print(f"{step_prefix} Đang reset Social Care Demo DB & khôi phục Champion V6 (@champion=v7)...", flush=True)
    try:
        res = _reset_via_http(base_url, admin_email, admin_password)
        rb = res.get("rollback", {})
        print(
            f"✓ Reset thành công qua API ({base_url})! "
            f"Model đang phục vụ: V6 (117 intents) · "
            f"MLflow @champion=v{rb.get('mlflow_champion_version')} · "
            f"@rollback=v{rb.get('mlflow_rollback_version')}",
            flush=True,
        )
    except httpx.HTTPError:
        engine = SocialCareEngine(enable_modal_remote=False, enable_online_translation=False)
        res = engine.reset_demo()
        rb = res.get("rollback", {})
        print(
            f"✓ Reset thành công trực tiếp (offline)! "
            f"Model đang phục vụ: V6 (117 intents) · "
            f"MLflow @champion=v{rb.get('mlflow_champion_version')} · "
            f"@rollback=v{rb.get('mlflow_rollback_version')}",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reset nhanh Luma Social Care Demo (và tùy chọn khôi phục sạch MLflow v1..v10)."
    )
    parser.add_argument(
        "--reset-mlflow",
        action="store_true",
        help="Khôi phục cả runtime/mlflow.db về bản gốc sạch v1..v10 (xóa các run test v11, v12...)",
    )
    parser.add_argument(
        "--clear-kaggle-runs",
        action="store_true",
        help="Xóa các thư mục run tạm trong runtime/social_care/kaggle_runs (vẫn giữ kaggle_cache V6)",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--admin-email", default="mlops@luma.vn")
    parser.add_argument(
        "--admin-password",
        default=os.getenv("SOCIAL_CARE_ADMIN_PASSWORD", "luma-admin"),
    )
    args = parser.parse_args()
    reset_demo_clean(
        reset_mlflow=args.reset_mlflow,
        clear_kaggle_runs=args.clear_kaggle_runs or args.reset_mlflow,
        base_url=args.base_url,
        admin_email=args.admin_email,
        admin_password=args.admin_password,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
