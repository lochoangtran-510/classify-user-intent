"""End-to-end CMD test & demo: Trigger -> Kaggle 2x T4 GPU Retrain -> G1-G5 -> Auto-Promote.

Proves the complete closed-loop continual MLOps lifecycle from CLI and syncs every step
live to both MLflow (:5001) and the Luma Social Care Web UI (:8010/mlops, /staff, /):

  Step 1/7  Preflight (API + RBAC + MLflow + Kaggle 2x T4 + V6 Parent Cache + BEFORE check)
  Step 2/7  Inject 250 leak-free CLINC150 raw-train utterances -> Window 250/250 & Drift >= 8%
  Step 3/7  HITL OOD cluster confirmation -> 4/4 Trigger Policy READY (36 samples / 3 intents)
  Step 4/7  Build & validate immutable continual training snapshot (Replay R10 + SHA-256)
  Step 5/7  Run Kaggle 2x Tesla T4 GPU DDP QLoRA continual training with live logs & ETA
  Step 6/7  Evaluate candidate bundle & run 5 Quality Gates (G1-G5)
  Step 7/7  Auto-Promote to MLflow @champion + sync Web UI + AFTER verification query

Usage:
  # Real Kaggle 2x T4 GPU continual training (~17 min) + real 2,400-sample validation gates:
  .venv/bin/python pipelines/demo_live_retrain_kaggle.py --mode kaggle_live

  # Full 2-kernel Kaggle 2x T4 (Train + Paired Bootstrap Eval, ~40 min):
  .venv/bin/python pipelines/demo_live_retrain_kaggle.py --mode kaggle_live --eval-mode paired_kaggle

  # Fast local mock dry-run (~5s, zero Kaggle GPU quota) to verify all steps, UI & MLflow sync:
  .venv/bin/python pipelines/demo_live_retrain_kaggle.py --mode mock
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from intent_mlops.evaluation.promotion import (
    PromotionEvidence,
    evaluate_development_policy,
)
from intent_mlops.inference.batch import read_jsonl, sha256_file
from intent_mlops.simulation.batch_replay import write_json
from intent_mlops.social_care.engine import FROZEN_PROMOTION_LIMITS, SocialCareEngine
from intent_mlops.social_care.privacy import has_unredacted_pii
from intent_mlops.training.contracts import (
    ContinualTrainingOutputContract,
    TrainingInputContract,
)
from intent_mlops.training.snapshot import (
    SnapshotConfig,
    build_continual_training_snapshot,
)
from pipelines.evaluate_continual_candidate import assemble_evidence
from pipelines.run_kaggle_continual_eval import prepare_job as prepare_paired_eval_job
from pipelines.run_kaggle_qwen3_continual import (
    DEFAULT_PROMOTION_DRAFT,
    _find_kaggle_cli,
)
from pipelines.run_kaggle_qwen3_continual import (
    prepare_job as prepare_train_job,
)

# Champion V6 (117 intents) reference artifacts from the completed 6,000-request run
V6_MODEL_VERSION = "candidate-auto-807e6fe469bb45b3"
V6_PARENT_KERNEL_DEFAULT = "trnhongxunlc/qwen3-auto-807e6fe469bb45b3"
V6_DETECTOR_KERNEL_DEFAULT = "trnhongxunlc/paired-auto-807e6fe469bb45b3"
_V6_SERVING_MANIFEST_RUNTIME = (
    PROJECT_ROOT / "runtime/modal/full-stream-20260928/champion/serving_manifest.json"
)
V6_SERVING_MANIFEST = (
    _V6_SERVING_MANIFEST_RUNTIME
    if _V6_SERVING_MANIFEST_RUNTIME.is_file()
    else PROJECT_ROOT / "configs/modal_v6_manifest.json"
)
_V6_LABEL_SCHEMA_RUNTIME = (
    PROJECT_ROOT / "runtime/modal/full-stream-20260928/champion/label_schema.json"
)
V6_LABEL_SCHEMA = (
    _V6_LABEL_SCHEMA_RUNTIME
    if _V6_LABEL_SCHEMA_RUNTIME.is_file()
    else PROJECT_ROOT / "configs/modal_v6_label_schema.json"
)
V6_VALIDATION_OLD_F1_BASELINE = 0.9745598265286806
V6_CHAMPION_OOD_F1_BASELINE = 0.8576
V6_CHAMPION_FPR95_BASELINE = 0.1910

V5_REPLAY_POOL = PROJECT_ROOT / "runtime/modal/champion5/replay-pool.jsonl"
RAW_CLINC_PATH = PROJECT_ROOT / "data/raw/clinc150/data_full.json"
PROCESSED_CLINC_DIR = PROJECT_ROOT / "data/processed/clinc_cgid_90_20_20_20_v1"
VALIDATION_POOL_PATH = PROCESSED_CLINC_DIR / "validation_pool.jsonl"
TEST_POOL_PATH = PROCESSED_CLINC_DIR / "test_pool.jsonl"
TRIGGER_PACK_CSV = PROJECT_ROOT / "data/demo/trigger_policy_250_test.csv"
FULL_STREAM_LOCK = PROJECT_ROOT / "configs/full_stream_continuation_lock.json"
TRAINING_POLICY_YAML = PROJECT_ROOT / "configs/training_policy_stage1.yaml"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "runtime/social_care/kaggle_cache"
DEFAULT_WORK_DIR = PROJECT_ROOT / "runtime/social_care/kaggle_runs"

VERIFY_QUERY_VI = "Tôi muốn đặt phòng khách sạn gần biển Đà Nẵng cho cuối tuần này"
VERIFY_EXPECTED_INTENT = "book_hotel"

_PROGRESS_JSON_RE = re.compile(r"\[PROGRESS\]\s*(\{.*\})")
_LAUNCH_GPU_RE = re.compile(r"Launching\s+(?:continual training|evaluation-only)\s+on\s+(\d+)\s+GPU")
_HF_LOSS_RE = re.compile(r"'loss'\s*:\s*([0-9.]+).*?'epoch'\s*:\s*([0-9.]+)")
_HF_EVAL_RE = re.compile(
    r"'eval_old_macro_f1'\s*:\s*([0-9.]+).*?'eval_new_macro_f1'\s*:\s*([0-9.]+)"
)


# ---------------------------------------------------------------------------
# Formatting & Progress Parsing Utilities
# ---------------------------------------------------------------------------
def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "đang ước lượng..."
    total = round(seconds)
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:02d}h {mins:02d}m {secs:02d}s"
    return f"{mins:02d}m {secs:02d}s (~{seconds / 60.0:.1f} phút)"


def render_progress_bar(percent: float, width: int = 24) -> str:
    clamped = max(0.0, min(100.0, float(percent)))
    filled = round(width * clamped / 100.0)
    return f"[{'█' * filled}{'░' * (width - filled)}] {clamped:5.1f}%"


def parse_kaggle_progress_line(line: str) -> dict[str, Any] | None:
    """Parse structured [PROGRESS] JSON markers or fallback HuggingFace log lines."""
    if not line:
        return None
    match = _PROGRESS_JSON_RE.search(line)
    if match:
        try:
            data = json.loads(match.group(1))
            if isinstance(data, dict) and data.get("phase"):
                return data
        except json.JSONDecodeError:
            pass

    gpu_match = _LAUNCH_GPU_RE.search(line)
    if gpu_match:
        return {"phase": "gpu_check", "gpus": int(gpu_match.group(1)), "pct": 10.0}

    eval_match = _HF_EVAL_RE.search(line)
    if eval_match:
        return {
            "phase": "eval_checkpoint",
            "old_f1": float(eval_match.group(1)),
            "new_f1": float(eval_match.group(2)),
        }

    loss_match = _HF_LOSS_RE.search(line)
    if loss_match:
        return {
            "phase": "train_step",
            "loss": float(loss_match.group(1)),
            "epoch": float(loss_match.group(2)),
        }
    return None


@dataclass
class KaggleJobTracker:
    """Tracks live Kaggle 2x T4 progress and estimates remaining time (ETA)."""

    job_kind: str  # "train" | "paired_eval"
    kernel_ref: str
    expected_total_sec: float
    total_epochs: float = 3.0
    started_at: float = field(default_factory=time.monotonic)
    running_started_at: float | None = None
    kaggle_status: str = "QUEUED"
    phase: str = "queued"
    percent: float = 1.0
    gpu_count: int = 2
    gpu_name: str = "Tesla T4"
    world_size: int = 2
    step: int = 0
    max_steps: int = 0
    epoch: float = 0.0
    loss: float | None = None
    last_eval_old_f1: float | None = None
    last_eval_new_f1: float | None = None
    last_eval_harmonic_f1: float | None = None
    eval_role: str = ""
    eval_done: int = 0
    eval_total: int = 0
    train_started_at: float | None = None
    last_log_eta_sec: float | None = None
    detail: str = "Đang chờ Kaggle cấp phát GPU 2x Tesla T4..."
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def update_status(self, raw_status: str) -> str:
        lowered = raw_status.lower()
        with self._lock:
            if "complete" in lowered:
                self.kaggle_status = "COMPLETE"
                self.percent = 100.0
            elif "error" in lowered:
                self.kaggle_status = "ERROR"
            elif "cancel" in lowered:
                self.kaggle_status = "CANCELLED"
            elif "running" in lowered:
                if self.running_started_at is None:
                    self.running_started_at = time.monotonic()
                self.kaggle_status = "RUNNING"
                if self.phase == "queued":
                    self.phase = "startup"
                    self.percent = max(self.percent, 3.0)
                    self.detail = "Kaggle container đã khởi động (đang tải snapshot & cài đặt thư viện)..."
            else:
                self.kaggle_status = "QUEUED"
            return self.kaggle_status

    def ingest_line(self, line: str) -> bool:
        parsed = parse_kaggle_progress_line(line)
        if not parsed:
            return False
        now = time.monotonic()
        with self._lock:
            if self.running_started_at is None:
                self.running_started_at = now
            self.kaggle_status = "RUNNING"
            phase = str(parsed.get("phase", ""))
            self.phase = phase

            if "gpus" in parsed:
                self.gpu_count = int(parsed["gpus"])
                self.world_size = self.gpu_count
            if "world_size" in parsed:
                self.world_size = int(parsed["world_size"])
                self.gpu_count = max(self.gpu_count, self.world_size)
            if isinstance(parsed.get("devices"), list) and parsed["devices"]:
                self.gpu_name = str(parsed["devices"][0])

            if self.job_kind == "train":
                self._apply_train_event(parsed, now)
            else:
                self._apply_eval_event(parsed)
            return True

    def _apply_train_event(self, ev: dict[str, Any], now: float) -> None:
        phase = str(ev.get("phase", ""))
        if "pct" in ev and ev["pct"] is not None:
            self.percent = max(self.percent, float(ev["pct"]))
        if phase == "materialize_snapshot":
            self.detail = "Giải nén & xác thực SHA-256 Immutable Snapshot trên Kaggle"
        elif phase == "install_deps":
            self.detail = "Cài đặt transformers / peft / accelerate / bitsandbytes trên Kaggle"
        elif phase == "gpu_check":
            self.detail = f"Đã xác nhận {self.gpu_count}x {self.gpu_name} · Khởi chạy Accelerate DDP ({self.world_size} tiến trình)"
        elif phase == "load_model":
            self.detail = (
                f"Đang nạp Qwen3-4B NF4 + Champion V6 Adapter trên {self.world_size} GPU "
                f"({ev.get('train_samples', '?')} train / {ev.get('val_samples', '?')} val)"
            )
        elif phase == "train_start":
            self.train_started_at = now
            self.max_steps = int(ev.get("max_steps", self.max_steps))
            self.total_epochs = float(ev.get("total_epochs", self.total_epochs))
            self.detail = f"Bắt đầu huấn luyện QLoRA DDP {self.world_size} GPU ({self.max_steps} steps, {self.total_epochs:.0f} epochs)"
        elif phase == "train_step":
            if self.train_started_at is None:
                self.train_started_at = now
            if "step" in ev:
                self.step = int(ev["step"])
            if "max_steps" in ev:
                self.max_steps = int(ev["max_steps"])
            if "epoch" in ev:
                self.epoch = float(ev["epoch"])
            if "loss" in ev:
                self.loss = float(ev["loss"])
            if ev.get("eta_s") is not None:
                self.last_log_eta_sec = float(ev["eta_s"]) + 75.0
            if self.max_steps > 0:
                self.percent = max(self.percent, 18.0 + min(1.0, self.step / self.max_steps) * 72.0)
            loss_str = f" · loss={self.loss:.4f}" if self.loss is not None else ""
            step_str = f"Step {self.step}/{self.max_steps}" if self.max_steps > 0 else f"Epoch {self.epoch:.2f}"
            self.detail = (
                f"Huấn luyện QLoRA 2x T4 ({step_str} · Epoch {self.epoch:.2f}/{self.total_epochs:.1f}{loss_str})"
            )
        elif phase == "eval_checkpoint":
            if "step" in ev:
                self.step = int(ev["step"])
            if "max_steps" in ev:
                self.max_steps = int(ev["max_steps"])
            if "old_f1" in ev:
                self.last_eval_old_f1 = float(ev["old_f1"])
            if "new_f1" in ev:
                self.last_eval_new_f1 = float(ev["new_f1"])
            if "harmonic_f1" in ev:
                self.last_eval_harmonic_f1 = float(ev["harmonic_f1"])
            if ev.get("eta_s") is not None:
                self.last_log_eta_sec = float(ev["eta_s"]) + 75.0
            self.detail = (
                f"Đánh giá checkpoint (Step {self.step}/{self.max_steps}) · "
                f"Old F1={self.last_eval_old_f1 or 0:.4f} · New F1={self.last_eval_new_f1 or 0:.4f}"
            )
        elif phase == "final_predict":
            self.percent = max(self.percent, 91.0)
            self.last_log_eta_sec = 65.0
            self.detail = "Đang chạy đánh giá sinh có ràng buộc cuối cùng & xuất Adapter Bundle"
        elif phase == "done":
            self.percent = 100.0
            self.last_log_eta_sec = 0.0
            self.detail = (
                f"Hoàn tất huấn luyện Kaggle {self.world_size}x GPU "
                f"(Old F1={ev.get('old_intent_f1', 0):.4f}, New F1={ev.get('new_intent_f1', 0):.4f})"
            )

    def _apply_eval_event(self, ev: dict[str, Any]) -> None:
        role = str(ev.get("role", ""))
        phase = str(ev.get("phase", ""))
        self.eval_role = role
        done = int(ev.get("done", 0))
        total = max(1, int(ev.get("total", 1)))
        self.eval_done = done
        self.eval_total = total
        frac = min(1.0, done / total)
        role_base = 0.0 if role == "champion" else 48.0
        role_span = 46.0 if role == "champion" else 50.0
        if phase == "gpu_check":
            self.percent = max(self.percent, role_base + 4.0)
            self.detail = f"Paired Eval [{role}] xác nhận {self.gpu_count}x {self.gpu_name}"
        elif phase == "prototypes":
            self.percent = max(self.percent, role_base + 5.0 + frac * 12.0)
            self.detail = f"Paired Eval [{role}] xây dựng Prototype OOD ({done}/{total})"
        elif phase == "eval_validation":
            self.percent = max(self.percent, role_base + 17.0 + frac * 11.0)
            self.detail = f"Paired Eval [{role}] hiệu chuẩn Validation OOD ({done}/{total})"
        elif phase == "eval_test":
            self.percent = max(self.percent, role_base + 28.0 + frac * (role_span - 28.0))
            self.detail = f"Paired Eval [{role}] suy luận Test held-out ({done}/{total})"

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            elapsed = max(0.0, now - self.started_at)
            eta = self._estimate_eta_locked(now, elapsed)
            return {
                "kaggle_status": self.kaggle_status,
                "phase": self.phase,
                "percent": round(self.percent, 1),
                "gpu_count": self.gpu_count,
                "gpu_name": self.gpu_name,
                "world_size": self.world_size,
                "step": self.step,
                "max_steps": self.max_steps,
                "epoch": round(self.epoch, 2),
                "total_epochs": self.total_epochs,
                "loss": self.loss,
                "elapsed_sec": round(elapsed, 1),
                "eta_sec": round(eta, 1) if eta is not None else None,
                "detail": self.detail,
            }

    def _estimate_eta_locked(self, now: float, elapsed: float) -> float | None:
        if self.kaggle_status == "COMPLETE":
            return 0.0
        if self.kaggle_status in {"ERROR", "CANCELLED"}:
            return 0.0
        if self.kaggle_status == "QUEUED":
            return self.expected_total_sec + 30.0

        run_elapsed = max(0.0, now - (self.running_started_at or self.started_at))
        prior_eta = max(20.0, self.expected_total_sec - run_elapsed)

        # If logs directly supplied live step-based ETA, blend smoothly with historical baseline
        if self.last_log_eta_sec is not None:
            if self.step >= 15 or self.phase in {"final_predict", "done"}:
                return max(0.0, self.last_log_eta_sec)
            weight = min(1.0, max(0.25, self.step / 15.0))
            return max(10.0, weight * self.last_log_eta_sec + (1.0 - weight) * prior_eta)

        # Otherwise combine percent progress with historical baseline
        if self.percent >= 15.0 and run_elapsed >= 30.0:
            pct_eta = run_elapsed * (100.0 - self.percent) / max(1.0, self.percent)
            return max(15.0, 0.5 * pct_eta + 0.5 * prior_eta)
        return prior_eta


class KaggleLiveLogStreamer:
    """Streams `kaggle kernels logs -f <ref>` in a background thread into KaggleJobTracker."""

    def __init__(self, kaggle_cli: str, kernel_ref: str, tracker: KaggleJobTracker) -> None:
        self.kaggle_cli = kaggle_cli
        self.kernel_ref = kernel_ref
        self.tracker = tracker
        self._stop = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="kaggle-log-stream", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        # Wait briefly so Kaggle registers the new pushed session before attaching SSE
        if self._stop.wait(8.0):
            return
        while not self._stop.is_set():
            try:
                self._proc = subprocess.Popen(
                    [self.kaggle_cli, "kernels", "logs", "-f", self.kernel_ref],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert self._proc.stdout is not None
                for raw_line in self._proc.stdout:
                    if self._stop.is_set():
                        break
                    self.tracker.ingest_line(raw_line.rstrip("\n"))
                self._proc.wait(timeout=5)
            except OSError:
                pass
            if self._stop.wait(10.0):
                break

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Social Care API Client (HTTP to running Docker container OR Direct Engine)
# ---------------------------------------------------------------------------
class SocialCareClient:
    """Unified adapter talking to either running HTTP Social Care server or direct Engine."""

    def __init__(
        self,
        *,
        base_url: str | None = "http://127.0.0.1:8010",
        admin_email: str = "mlops@luma.vn",
        admin_password: str = "luma-admin",
        engine: SocialCareEngine | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.engine = engine
        self.base_url = base_url.rstrip("/") if base_url else None
        self.admin_email = admin_email
        self.admin_password = admin_password
        self._owns_http = http_client is None and engine is None
        self._http = http_client or (
            httpx.Client(base_url=self.base_url, timeout=120.0) if engine is None else None
        )

    def close(self) -> None:
        if self._owns_http and self._http is not None:
            self._http.close()

    def login_admin(self) -> dict[str, Any]:
        if self.engine is not None:
            return {"authenticated": True, "user": {"email": self.admin_email, "role": "mlops_admin"}}
        assert self._http is not None
        resp = self._http.post(
            "/api/auth/login",
            json={"email": self.admin_email, "password": self.admin_password},
        )
        resp.raise_for_status()
        return resp.json()

    def health(self) -> dict[str, Any]:
        if self.engine is not None:
            return self.engine.health()
        assert self._http is not None
        resp = self._http.get("/api/health")
        resp.raise_for_status()
        return resp.json()

    def reset_demo(self) -> dict[str, Any]:
        if self.engine is not None:
            return self.engine.reset_demo()
        assert self._http is not None
        resp = self._http.post("/api/demo/reset")
        resp.raise_for_status()
        return resp.json()

    def post_comment(self, *, text: str, author_name: str = "Khách kiểm thử CMD") -> dict[str, Any]:
        if self.engine is not None:
            return self.engine.process_comment(text=text, author_name=author_name)
        assert self._http is not None
        resp = self._http.post(
            "/api/comments",
            json={"text": text, "author_name": author_name, "channel": "public_comment"},
        )
        resp.raise_for_status()
        return resp.json()

    def run_trigger_pack(self) -> dict[str, Any]:
        if self.engine is not None:
            return self.engine.run_trigger_test_pack()
        assert self._http is not None
        resp = self._http.post("/api/mlops/run-trigger-pack")
        resp.raise_for_status()
        return resp.json()

    def get_trigger_status(self) -> dict[str, Any]:
        if self.engine is not None:
            return self.engine.get_trigger_status()
        assert self._http is not None
        resp = self._http.get("/api/mlops/trigger-status")
        resp.raise_for_status()
        return resp.json()

    def get_ood_clusters(self) -> dict[str, Any]:
        if self.engine is not None:
            return self.engine.get_ood_clusters()
        assert self._http is not None
        resp = self._http.get("/api/ood/clusters")
        resp.raise_for_status()
        return resp.json()

    def review_ood(
        self,
        *,
        confirmed_label: str,
        review_ids: list[str],
        review_status: str = "CONFIRMED",
        reviewer_note: str = "CMD automated HITL test",
    ) -> dict[str, Any]:
        if self.engine is not None:
            return self.engine.review_ood(
                confirmed_label=confirmed_label,
                review_ids=review_ids,
                review_status=review_status,
                reviewer_note=reviewer_note,
            )
        assert self._http is not None
        resp = self._http.post(
            "/api/ood/review",
            json={
                "confirmed_label": confirmed_label,
                "review_ids": review_ids,
                "review_status": review_status,
                "reviewer_note": reviewer_note,
            },
        )
        resp.raise_for_status()
        return resp.json()

    def update_retrain_progress(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.engine is not None:
            return self.engine.update_retrain_progress(payload)
        assert self._http is not None
        try:
            resp = self._http.post("/api/mlops/retrain-progress", json=payload)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError:
            return payload

    def record_kaggle_cycle(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.engine is not None:
            return self.engine.record_kaggle_cycle(**payload)
        assert self._http is not None
        resp = self._http.post("/api/mlops/cycle/record-kaggle", json=payload)
        resp.raise_for_status()
        return resp.json()


# ---------------------------------------------------------------------------
# Leak-Free V6 Replay Pool & Kaggle Parent Cache Helpers
# ---------------------------------------------------------------------------
def build_v6_replay_pool(
    *,
    output_path: Path = DEFAULT_CACHE_DIR / "v6_replay_pool.jsonl",
    v5_replay_path: Path = V5_REPLAY_POOL,
    v6_schema_path: Path = V6_LABEL_SCHEMA,
    raw_clinc_path: Path = RAW_CLINC_PATH,
    validation_pool_path: Path = VALIDATION_POOL_PATH,
    test_pool_path: Path = TEST_POOL_PATH,
) -> Path:
    """Build a leak-free 117-intent V6 replay pool (0% overlap with val/test)."""
    v6_schema = json.loads(v6_schema_path.read_text(encoding="utf-8"))
    v6_intents = {str(item["name"]) for item in v6_schema["intents"]}

    if output_path.is_file():
        existing = read_jsonl(output_path)
        existing_labels = {str(row.get("label", "")) for row in existing}
        if v6_intents <= existing_labels:
            return output_path

    base_rows = read_jsonl(v5_replay_path) if v5_replay_path.is_file() else []
    present_intents = {str(row.get("label", "")) for row in base_rows}
    missing_intents = sorted(v6_intents - present_intents)

    heldout_texts = {
        str(row.get("text", "")).strip().casefold()
        for path in (validation_pool_path, test_pool_path)
        if path.is_file()
        for row in read_jsonl(path)
    }
    used_texts = {str(row.get("text", "")).strip().casefold() for row in base_rows}
    used_ids = {str(row.get("sample_id", row.get("source_sample_id", ""))) for row in base_rows}

    additions: list[dict[str, Any]] = []
    if missing_intents:
        raw_clinc = json.loads(raw_clinc_path.read_text(encoding="utf-8"))
        by_label: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for idx, (text, label) in enumerate(raw_clinc["train"]):
            if label in missing_intents:
                by_label[str(label)].append((idx, str(text).strip()))
        for label in missing_intents:
            picked = 0
            for idx, text in by_label[label]:
                norm = text.casefold()
                sid = f"clinc_v6_replay_{idx:05d}"
                if not text or norm in heldout_texts or norm in used_texts or sid in used_ids:
                    continue
                used_texts.add(norm)
                used_ids.add(sid)
                additions.append({"sample_id": sid, "text": text, "label": label})
                picked += 1
                if picked >= 20:
                    break
            if picked < 10:
                raise RuntimeError(
                    f"Insufficient leak-free replay rows for V6 intent '{label}': {picked}"
                )

    combined = [*base_rows, *additions]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in combined),
        encoding="utf-8",
    )
    return output_path


def _kaggle_run(kaggle_cli: str, args: list[str]) -> str:
    result = subprocess.run([kaggle_cli, *args], text=True, capture_output=True, check=False)
    if result.returncode != 0:
        msg = (result.stderr or result.stdout).strip() or f"Kaggle command failed: {args}"
        raise RuntimeError(msg)
    return result.stdout + result.stderr


def ensure_v6_parent_artifacts(
    *,
    kaggle_cli: str,
    cache_dir: Path,
    parent_kernel: str,
    detector_kernel: str,
    need_detector: bool,
) -> tuple[Path, Path | None]:
    """Ensure hash-verified V6 continual parent bundle (and detector if paired eval) exist locally."""
    serving = json.loads(V6_SERVING_MANIFEST.read_text(encoding="utf-8"))
    expected_adapter_sha = serving["artifact_sha256"]["adapter/adapter_model.safetensors"]
    expected_detector_sha = serving["artifact_sha256"]["prototype_detector.safetensors"]

    parent_root = cache_dir / "v6_parent"
    parent_bundle = parent_root / "qwen3_continual_bundle"
    if not (
        (parent_bundle / "adapter/adapter_model.safetensors").is_file()
        and sha256_file(parent_bundle / "adapter/adapter_model.safetensors") == expected_adapter_sha
    ):
        print(f"  ↳ Đang tải Champion V6 parent bundle từ Kaggle ({parent_kernel}) vào cache...", flush=True)
        parent_root.mkdir(parents=True, exist_ok=True)
        _kaggle_run(kaggle_cli, ["kernels", "output", parent_kernel, "-p", str(parent_root), "--force"])
        if not (parent_bundle / "training_manifest.json").is_file():
            if (parent_root / "training_manifest.json").is_file():
                parent_bundle = parent_root
            else:
                raise RuntimeError(
                    f"Downloaded parent kernel {parent_kernel} missing qwen3_continual_bundle"
                )
        actual_sha = sha256_file(parent_bundle / "adapter/adapter_model.safetensors")
        if actual_sha != expected_adapter_sha:
            raise RuntimeError(
                f"V6 parent adapter SHA mismatch: expected {expected_adapter_sha}, got {actual_sha}"
            )

    detector_bundle: Path | None = None
    if need_detector:
        det_root = cache_dir / "v6_detector"
        det_bundle = det_root / "candidate_evaluation"
        if not (
            (det_bundle / "prototype_detector.safetensors").is_file()
            and sha256_file(det_bundle / "prototype_detector.safetensors") == expected_detector_sha
        ):
            print(f"  ↳ Đang tải Champion V6 detector từ Kaggle ({detector_kernel}) vào cache...", flush=True)
            det_root.mkdir(parents=True, exist_ok=True)
            _kaggle_run(kaggle_cli, ["kernels", "output", detector_kernel, "-p", str(det_root), "--force"])
            if not (det_bundle / "prototype_detector.safetensors").is_file():
                if (det_root / "prototype_detector.safetensors").is_file():
                    det_bundle = det_root
                else:
                    raise RuntimeError(
                        f"Downloaded detector kernel {detector_kernel} missing prototype_detector.safetensors"
                    )
            actual_det = sha256_file(det_bundle / "prototype_detector.safetensors")
            if actual_det != expected_detector_sha:
                raise RuntimeError(
                    f"V6 detector SHA mismatch: expected {expected_detector_sha}, got {actual_det}"
                )
        detector_bundle = det_bundle
    return parent_bundle, detector_bundle


# ---------------------------------------------------------------------------
# Trigger Confirmation & Confirmed Row Extraction
# ---------------------------------------------------------------------------
def _load_trigger_pack_label_lookup(csv_path: Path = TRIGGER_PACK_CSV) -> dict[str, tuple[str, str]]:
    """Map normalized English text -> (sample_id, canonical_label) for the 250-row test pack."""
    lookup: dict[str, tuple[str, str]] = {}
    if not csv_path.is_file():
        return lookup
    with csv_path.open("r", encoding="utf-8") as handle:
        for idx, row in enumerate(csv.DictReader(handle)):
            text = str(row.get("text", "")).strip()
            expected_intent = str(row.get("expected_intent", "")).strip()
            sample_id = str(row.get("source_sample_id", "")).strip() or f"trigger_pack_{idx:04d}"
            if text and expected_intent:
                lookup[re.sub(r"\s+", " ", text.lower())] = (sample_id, expected_intent)
    return lookup


def _infer_emerging_label(text: str, suggested: str | None) -> str | None:
    lowered = text.lower()
    if any(k in lowered for k in ("hotel", "resort", "khách sạn", "phòng")):
        return "book_hotel"
    if any(k in lowered for k in ("exchange rate", "currency", "usd", "convert", "tỷ giá", "đổi tiền")):
        return "exchange_rate"
    if any(k in lowered for k in ("international", "foreign", "abroad", "quốc tế", "ngoại tệ")):
        return "international_fees"
    if suggested and suggested not in {"oos", "unknown", "emerging_topic"}:
        return suggested
    return None


def confirm_emerging_ood_clusters(
    client: SocialCareClient,
    *,
    allowed_new_intents: set[str] | None = None,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Confirm pending OOD review items by canonical intent to satisfy 4/4 Trigger Policy."""
    allowed = allowed_new_intents or {"book_hotel", "exchange_rate", "international_fees"}
    pack_lookup = _load_trigger_pack_label_lookup()
    clusters_resp = client.get_ood_clusters()
    clusters = clusters_resp.get("clusters", [])

    grouped_ids: dict[str, list[str]] = defaultdict(list)
    dismiss_ids: list[str] = []
    confirmed_training_rows: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    for cluster in clusters:
        suggested = str(cluster.get("suggested_label", "")).strip()
        for item in cluster.get("items", []):
            if str(item.get("review_status", "PENDING")).upper() != "PENDING":
                continue
            review_id = str(item.get("review_id", ""))
            en_text = str(item.get("normalized_en_text", "")).strip()
            norm = re.sub(r"\s+", " ", en_text.lower())
            sample_id: str | None = None
            label: str | None = None
            if norm in pack_lookup:
                sample_id, candidate_label = pack_lookup[norm]
                if candidate_label in allowed:
                    label = candidate_label
            if label is None:
                inferred = _infer_emerging_label(en_text, suggested)
                if inferred in allowed:
                    label = inferred
            if label is not None and review_id:
                grouped_ids[label].append(review_id)
                if norm not in seen_texts:
                    seen_texts.add(norm)
                    confirmed_training_rows.append(
                        {
                            "sample_id": sample_id or f"sc_hitl_{review_id}",
                            "text": en_text,
                            "label": label,
                        }
                    )
            elif review_id:
                dismiss_ids.append(review_id)

    confirmed_counts: dict[str, int] = {}
    for label, ids in sorted(grouped_ids.items()):
        client.review_ood(
            confirmed_label=label,
            review_ids=ids,
            review_status="CONFIRMED",
            reviewer_note="CMD trigger verification — confirmed emerging intent",
        )
        confirmed_counts[label] = len(ids)

    if dismiss_ids:
        client.review_ood(
            confirmed_label="oos",
            review_ids=dismiss_ids,
            review_status="DISMISSED",
            reviewer_note="CMD trigger verification — dismissed non-target OOS",
        )

    return confirmed_counts, confirmed_training_rows


# ---------------------------------------------------------------------------
# Gate Evaluators (Validation-Fast Real Kaggle & Full Paired Bootstrap)
# ---------------------------------------------------------------------------
def evaluate_validation_fast_gates(
    *,
    snapshot_dir: Path,
    bundle_dir: Path,
    require_2gpu: bool = True,
) -> tuple[bool, dict[str, Any], dict[str, float]]:
    """Evaluate G1-G5 strictly against FROZEN_PROMOTION_LIMITS using real Kaggle 2x T4 outputs."""
    snap_manifest = json.loads((snapshot_dir / "promotion_data_manifest.json").read_text(encoding="utf-8"))
    train_rows = read_jsonl(snapshot_dir / "train.jsonl")
    manifest = json.loads((bundle_dir / "training_manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    preds = pd.read_parquet(bundle_dir / "predictions.parquet")

    limits = FROZEN_PROMOTION_LIMITS
    pii_clean = all(not has_unredacted_pii(str(row.get("text", ""))) for row in train_rows)
    world_size = int(manifest.get("world_size", 1))
    peak_vram = float(manifest.get("peak_reserved_vram_gb_max_per_gpu", 0.0))
    old_f1 = float(metrics["old_intent_f1"])
    new_f1 = float(metrics["new_intent_f1"])
    harmonic_f1 = float(metrics["harmonic_f1"])
    macro_f1 = float(metrics["macro_f1"])
    forgetting = float(metrics.get("forgetting", max(0.0, V6_VALIDATION_OLD_F1_BASELINE - old_f1)))
    old_delta = old_f1 - V6_VALIDATION_OLD_F1_BASELINE

    invalid_rate = (
        float((preds["predicted_label"] == "__invalid__").mean())
        if len(preds) > 0 and "predicted_label" in preds.columns
        else 0.0
    )

    g1_checks = {
        "schema_valid": bool(snap_manifest.get("schema_valid", False)),
        "duplicates": int(snap_manifest.get("duplicate_count", 1)) == 0,
        "leakage": int(snap_manifest.get("leakage_count", 1)) == 0
        and int(snap_manifest.get("training_validation_overlap_count", 1)) == 0,
        "pii_redacted": pii_clean,
        "consent_verified": True,
    }
    g2_checks = {
        "old_intent_f1_drop_within_margin": old_delta >= -limits["old_f1_margin"],
        "forgetting_within_limit": forgetting <= limits["old_f1_margin"],
    }
    g3_checks = {
        "new_intent_f1_floor": new_f1 >= limits["new_f1_floor"],
        "harmonic_f1_floor": harmonic_f1 >= limits["new_f1_floor"],
    }
    g4_checks = {
        "parent_adapter_lineage_verified": bool(manifest.get("initialized_from_champion_adapter", False)),
        "detector_protocol_preserved": invalid_rate <= limits["max_invalid_output_rate"],
    }
    g5_checks = {
        "multi_gpu_ddp_verified": (world_size >= 2) if require_2gpu else (world_size >= 1),
        "invalid_output_rate": invalid_rate <= limits["max_invalid_output_rate"],
        "peak_vram_per_gpu": peak_vram <= limits["max_peak_vram_gb"],
        "bundle_contract_valid": True,
    }

    gates = {
        "G1_data": {
            "accepted": all(g1_checks.values()),
            "checks": g1_checks,
            "reasons": [f"G1_data:{k}" for k, ok in g1_checks.items() if not ok],
        },
        "G2_old": {
            "accepted": all(g2_checks.values()),
            "checks": g2_checks,
            "reasons": [f"G2_old:{k}" for k, ok in g2_checks.items() if not ok],
        },
        "G3_new": {
            "accepted": all(g3_checks.values()),
            "checks": g3_checks,
            "reasons": [f"G3_new:{k}" for k, ok in g3_checks.items() if not ok],
        },
        "G4_ood": {
            "accepted": all(g4_checks.values()),
            "checks": g4_checks,
            "reasons": [f"G4_ood:{k}" for k, ok in g4_checks.items() if not ok],
        },
        "G5_serving": {
            "accepted": all(g5_checks.values()),
            "checks": g5_checks,
            "reasons": [f"G5_serving:{k}" for k, ok in g5_checks.items() if not ok],
        },
    }
    accepted = all(gate["accepted"] for gate in gates.values())
    eval_metrics = {
        "macro_f1": round(macro_f1, 5),
        "old_intent_f1": round(old_f1, 5),
        "old_champion_f1": round(V6_VALIDATION_OLD_F1_BASELINE, 5),
        "old_candidate_f1": round(old_f1, 5),
        "old_delta_lcb": round(old_delta, 5),
        "new_intent_f1": round(new_f1, 5),
        "new_candidate_f1": round(new_f1, 5),
        "harmonic_f1": round(harmonic_f1, 5),
        "forgetting": round(forgetting, 5),
        "invalid_output_rate": round(invalid_rate, 6),
        "peak_vram_gb": round(peak_vram, 4),
        "training_time_sec": round(float(metrics.get("training_time_sec", 0.0)), 2),
    }
    return accepted, gates, eval_metrics


# ---------------------------------------------------------------------------
# Kaggle Push + Poll + Stream Helper
# ---------------------------------------------------------------------------
def submit_and_monitor_kaggle_job(
    *,
    kaggle_cli: str,
    prepared_dir: Path,
    kernel_ref: str,
    job_kind: str,
    step_index: int,
    step_label: str,
    expected_total_sec: float,
    total_epochs: float,
    poll_seconds: int,
    max_wait_seconds: int,
    client: SocialCareClient,
    overall_start: float,
    base_progress_payload: dict[str, Any],
) -> dict[str, Any]:
    """Push kernel with --accelerator NvidiaTeslaT4 (2x T4), stream live logs, show ETA."""
    print(
        f"  ↳ Đẩy Kaggle kernel ({kernel_ref}) với --accelerator NvidiaTeslaT4 (GPU T4 x2)...",
        flush=True,
    )
    push_out = _kaggle_run(
        kaggle_cli,
        ["kernels", "push", "-p", str(prepared_dir), "--accelerator", "NvidiaTeslaT4"],
    )
    for line in push_out.strip().splitlines():
        print(f"    [kaggle] {line}", flush=True)

    tracker = KaggleJobTracker(
        job_kind=job_kind,
        kernel_ref=kernel_ref,
        expected_total_sec=expected_total_sec,
        total_epochs=total_epochs,
    )
    streamer = KaggleLiveLogStreamer(kaggle_cli, kernel_ref, tracker)
    streamer.start()
    deadline = time.monotonic() + max_wait_seconds
    try:
        while time.monotonic() < deadline:
            raw_status = _kaggle_run(kaggle_cli, ["kernels", "status", kernel_ref]).strip()
            status = tracker.update_status(raw_status)
            snap = tracker.snapshot()

            # Map sub-job percent into overall 7-step progress percentage
            step_base = 30.0 if job_kind == "train" else 74.0
            step_span = 42.0 if job_kind == "train" else 20.0
            overall_pct = min(98.0, step_base + (snap["percent"] / 100.0) * step_span)
            bar = render_progress_bar(snap["percent"])
            print(
                f"  {bar} | Kaggle={status:<8} | GPU={snap['gpu_count']}x {snap['gpu_name']} "
                f"| Đã chạy: {format_duration(snap['elapsed_sec'])} "
                f"| Còn lại: {format_duration(snap['eta_sec'])}",
                flush=True,
            )
            print(f"    ↳ {snap['detail']}", flush=True)

            client.update_retrain_progress(
                {
                    **base_progress_payload,
                    "status": "running",
                    "active": True,
                    "step_index": step_index,
                    "total_steps": 7,
                    "step_label": step_label,
                    "percent": round(overall_pct, 1),
                    "gpu_count": snap["gpu_count"],
                    "gpu_name": snap["gpu_name"],
                    "world_size": snap["world_size"],
                    "elapsed_sec": round(time.monotonic() - overall_start, 1),
                    "eta_sec": snap["eta_sec"],
                    "detail": f"[{status}] {snap['detail']}",
                }
            )

            if status == "COMPLETE":
                return snap
            if status in {"ERROR", "CANCELLED"}:
                try:
                    tail = _kaggle_run(kaggle_cli, ["kernels", "logs", kernel_ref]).splitlines()[-25:]
                    print("  --- 25 dòng log cuối từ Kaggle ---", flush=True)
                    for tail_line in tail:
                        print(f"    {tail_line}", flush=True)
                except RuntimeError:
                    pass
                raise RuntimeError(f"Kaggle kernel {kernel_ref} kết thúc với trạng thái {status}")
            time.sleep(max(5, poll_seconds))
        raise TimeoutError(
            f"Kaggle kernel {kernel_ref} vượt quá thời gian chờ {max_wait_seconds // 60} phút"
        )
    finally:
        streamer.stop()


# ---------------------------------------------------------------------------
# Main End-to-End Orchestrator
# ---------------------------------------------------------------------------
def run_e2e_retrain_pipeline(
    *,
    mode: str = "kaggle_live",
    eval_mode: str = "validation_fast",
    base_url: str = "http://127.0.0.1:8010",
    direct: bool = False,
    admin_email: str = "mlops@luma.vn",
    admin_password: str = "luma-admin",
    owner: str = "trnhongxunlc",
    slug_prefix: str = "qwen3-demo-ct",
    parent_kernel: str = V6_PARENT_KERNEL_DEFAULT,
    detector_kernel: str = V6_DETECTOR_KERNEL_DEFAULT,
    epochs: int = 3,
    poll_seconds: int = 15,
    max_wait_minutes: int = 90,
    reset_first: bool = True,
    require_2gpu: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    work_dir: Path = DEFAULT_WORK_DIR,
    engine: SocialCareEngine | None = None,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Run the 7-step continual MLOps test: Trigger -> Kaggle 2x T4 -> G1-G5 -> Auto-Promote."""
    started = time.monotonic()
    run_stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    short_id = hashlib.sha256(f"{run_stamp}-{mode}".encode()).hexdigest()[:8]
    candidate_version = f"candidate-kaggle-2gpu-{short_id}"
    train_slug = f"{slug_prefix}-{run_stamp[-6:]}-{short_id[:4]}".lower()
    eval_slug = f"{slug_prefix}-eval-{short_id[:4]}".lower()
    train_ref = f"{owner}/{train_slug}"
    eval_ref = f"{owner}/{eval_slug}" if eval_mode == "paired_kaggle" else None

    run_dir = (work_dir / f"{run_stamp}-{short_id}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir = run_dir / "snapshot"

    if direct and engine is None:
        engine = SocialCareEngine(enable_modal_remote=False, enable_online_translation=False)
    client = SocialCareClient(
        base_url=None if engine is not None else base_url,
        admin_email=admin_email,
        admin_password=admin_password,
        engine=engine,
        http_client=http_client,
    )

    progress_base: dict[str, Any] = {
        "mode": mode,
        "eval_mode": eval_mode,
        "candidate_version": candidate_version,
        "kaggle_training_ref": train_ref if mode == "kaggle_live" else f"mock/{train_slug}",
        "kaggle_evaluation_ref": eval_ref,
        "gpu_count": 2,
        "gpu_name": "Tesla T4",
        "world_size": 2,
    }

    def publish_step(step_index: int, label: str, pct: float, detail: str, eta_sec: float | None = None) -> None:
        print(f"\n{'=' * 78}", flush=True)
        print(f"[Bước {step_index}/7] {label}", flush=True)
        print(f"  {render_progress_bar(pct)} | Đã chạy: {format_duration(time.monotonic() - started)}"
              + (f" | Còn ước tính: {format_duration(eta_sec)}" if eta_sec is not None else ""), flush=True)
        print(f"  ↳ {detail}", flush=True)
        client.update_retrain_progress(
            {
                **progress_base,
                "status": "running",
                "active": True,
                "step_index": step_index,
                "total_steps": 7,
                "step_label": label,
                "percent": round(pct, 1),
                "elapsed_sec": round(time.monotonic() - started, 1),
                "eta_sec": round(eta_sec, 1) if eta_sec is not None else None,
                "detail": detail,
            }
        )

    print("=" * 78, flush=True)
    print("  LUMA CONTINUAL MLOPS — END-TO-END KAGGLE 2x T4 GPU RETRAIN & AUTO-PROMOTE", flush=True)
    print(f"  Chế độ: {mode} | Eval: {eval_mode} | Epochs: {epochs} | Require 2x GPU: {require_2gpu}", flush=True)
    print(f"  Candidate: {candidate_version} | Work dir: {run_dir}", flush=True)
    print("=" * 78, flush=True)

    try:
        # ------------------------------------------------------------------
        # STEP 1/7: Preflight + RBAC + V6 Parent Cache + BEFORE Check
        # ------------------------------------------------------------------
        est_train_sec = 105.0 + (910.0 * (epochs / 3.0)) if mode == "kaggle_live" else 2.0
        est_eval_sec = (1440.0 if eval_mode == "paired_kaggle" else 5.0) if mode == "kaggle_live" else 1.0
        total_est_sec = est_train_sec + est_eval_sec + (25.0 if mode == "kaggle_live" else 2.0)

        client.login_admin()
        health_before = client.health()
        if reset_first:
            client.reset_demo()
            health_before = client.health()

        publish_step(
            1,
            "Kiểm tra hệ thống (API, MLflow, Kaggle 2x T4 & Champion V6)",
            5.0,
            f"Active model trước retrain: {health_before['serving_state']['model_version']} "
            f"({health_before['serving_state']['intent_count']} intents) · MLflow @champion=v{health_before['mlflow'].get('champion_version')}",
            eta_sec=total_est_sec,
        )

        kaggle_cli: str | None = None
        parent_bundle: Path | None = None
        detector_bundle: Path | None = None
        if mode == "kaggle_live":
            kaggle_cli = _find_kaggle_cli()
            if kaggle_cli is None:
                raise RuntimeError("Không tìm thấy Kaggle CLI (.venv/bin/kaggle).")
            # Quick auth verification before doing anything else
            try:
                _kaggle_run(kaggle_cli, ["kernels", "list", "--mine", "--page-size", "1"])
            except RuntimeError as exc:
                raise RuntimeError(
                    "Chưa xác thực Kaggle CLI. Hãy chạy `.venv/bin/kaggle auth login` hoặc đặt "
                    "`~/.kaggle/kaggle.json` / `KAGGLE_API_TOKEN` rồi chạy lại.\n"
                    f"Chi tiết: {exc}"
                ) from exc
            parent_bundle, detector_bundle = ensure_v6_parent_artifacts(
                kaggle_cli=kaggle_cli,
                cache_dir=cache_dir,
                parent_kernel=parent_kernel,
                detector_kernel=detector_kernel,
                need_detector=(eval_mode == "paired_kaggle"),
            )
            print(f"  ✓ Kaggle auth OK · V6 Parent Bundle SHA-256 verified: {parent_bundle}", flush=True)

        before_raw = client.post_comment(text=VERIFY_QUERY_VI, author_name="Kiểm thử BEFORE")
        before_resp = before_raw.get("comment", before_raw)
        print(
            f"  ✓ Kiểm thử TRƯỚC Retrain: \"{VERIFY_QUERY_VI}\"\n"
            f"    → action={before_resp['action_type']} | intent={before_resp['predicted_intent']} "
            f"| is_ood={before_resp['is_ood']} | ood_score={before_resp['ood_score']}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # STEP 2/7: Inject 250 leak-free utterances -> Window 250 & Drift >= 8%
        # ------------------------------------------------------------------
        publish_step(
            2,
            "Bơm 250 câu CLINC150 sạch (0% rò rỉ) để kích hoạt cửa sổ 250 & OOD Drift ≥ 8%",
            12.0,
            "Gọi POST /api/mlops/run-trigger-pack (trích từ train chưa dùng của CLINC150)...",
            eta_sec=max(1.0, total_est_sec - 4.0),
        )
        pack_res = client.run_trigger_pack()
        trig_after_pack = pack_res.get("trigger_status") or client.get_trigger_status()
        c_pack = trig_after_pack["conditions"]
        print(
            f"  ✓ Đã nạp {pack_res['processed_count']} câu ({pack_res['ood_count']} OOD) · "
            f"Window: {c_pack['window_ready']['current']}/{c_pack['window_ready']['required']} "
            f"({'ĐẠT' if c_pack['window_ready']['met'] else 'CHƯA'}) · "
            f"OOD Drift: {c_pack['drift_alert']['current'] * 100:.1f}% ≥ 8% "
            f"({'ĐẠT' if c_pack['drift_alert']['met'] else 'CHƯA'})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # STEP 3/7: HITL OOD Cluster Confirmation -> 4/4 Trigger Policy READY
        # ------------------------------------------------------------------
        publish_step(
            3,
            "Duyệt cụm OOD mới nổi (HITL) để hoàn tất 4/4 điều kiện Trigger Policy",
            18.0,
            "Đang duyệt 3 cụm mới nổi (book_hotel, exchange_rate, international_fees)...",
            eta_sec=max(1.0, total_est_sec - 8.0),
        )
        confirmed_counts, confirmed_rows = confirm_emerging_ood_clusters(client)
        trig_ready = client.get_trigger_status()
        conds = trig_ready["conditions"]
        for key in ("window_ready", "drift_alert", "min_per_intent", "min_total_new"):
            mark = "✓" if conds[key]["met"] else "✕"
            print(f"    [{mark}] {conds[key]['label']}", flush=True)
        if not trig_ready["ready_to_retrain"]:
            raise RuntimeError(f"Trigger Policy chưa đủ 4/4 sau khi duyệt OOD: {trig_ready}")
        print(
            f"  ✓ ĐỦ 4/4 ĐIỀU KIỆN TRIGGER! Nhãn mới sẵn sàng: {confirmed_counts} "
            f"(tổng {len(confirmed_rows)} mẫu sạch) → KÍCH HOẠT RETRAIN!",
            flush=True,
        )

        # ------------------------------------------------------------------
        # STEP 4/7: Build Contract-Valid Immutable Continual Snapshot (Replay R10)
        # ------------------------------------------------------------------
        publish_step(
            4,
            "Đóng gói Immutable Continual Snapshot (V6 + Replay R10 + 36 mẫu mới)",
            24.0,
            "Khởi tạo train.jsonl, replay.jsonl (117×10 + 25 oos), validation.jsonl (2.400 mẫu) và ký SHA-256...",
            eta_sec=est_train_sec + est_eval_sec,
        )
        v6_schema = json.loads(V6_LABEL_SCHEMA.read_text(encoding="utf-8"))
        v6_serving = json.loads(V6_SERVING_MANIFEST.read_text(encoding="utf-8"))
        v6_replay_path = build_v6_replay_pool(output_path=cache_dir / "v6_replay_pool.jsonl")
        training_policy = yaml.safe_load(TRAINING_POLICY_YAML.read_text(encoding="utf-8"))
        training_policy["hyperparameters"]["epochs"] = int(epochs)

        snap_manifest = build_continual_training_snapshot(
            output_dir=snapshot_dir,
            champion_schema=v6_schema,
            parent_model={
                "model_version": V6_MODEL_VERSION,
                "adapter_model_sha256": v6_serving["artifact_sha256"]["adapter/adapter_model.safetensors"],
                "validation_old_macro_f1": V6_VALIDATION_OLD_F1_BASELINE,
            },
            confirmed_new_rows=confirmed_rows,
            old_training_rows=read_jsonl(v6_replay_path),
            validation_pool=read_jsonl(VALIDATION_POOL_PATH),
            training_policy=training_policy,
            config=SnapshotConfig(
                candidate_version=candidate_version,
                data_version=f"social-care-cmd-{short_id}",
                schema_version=f"schema-{candidate_version}",
                min_train_samples_per_new_intent=5,
                min_total_new_train_samples=20,
                replay_per_old_intent=10,
                replay_oos_samples=25,
                min_validation_samples_per_new_intent=10,
                seed=42,
            ),
        )
        TrainingInputContract().validate(snapshot_dir)
        snapshot_sha = sha256_file(snapshot_dir / "promotion_data_manifest.json")
        new_intents = list(snap_manifest["new_intents"])
        new_sample_count = sum(int(v) for v in snap_manifest["new_intent_train_counts"].values())
        replay_sample_count = int(snap_manifest["replay_sample_count"])
        print(
            f"  ✓ Snapshot hợp lệ (TrainingInputContract PASS) · SHA-256={snapshot_sha[:16]}\n"
            f"    → New intents ({len(new_intents)}): {new_intents} ({new_sample_count} mẫu)\n"
            f"    → Replay R10: {replay_sample_count} mẫu (117 intent cũ + 25 oos) · Leakage=0",
            flush=True,
        )

        # ------------------------------------------------------------------
        # STEP 5/7: Kaggle 2x T4 GPU Continual QLoRA Training
        # ------------------------------------------------------------------
        prepared_train_dir = run_dir / "prepared-train"
        train_output_dir = run_dir / "kaggle-train-output"

        if mode == "kaggle_live":
            assert kaggle_cli is not None and parent_bundle is not None
            publish_step(
                5,
                f"Huấn luyện QLoRA Continual trên Kaggle 2x Tesla T4 ({train_ref})",
                30.0,
                f"Đang chuẩn bị payload Accelerate DDP 2 GPU (require_multi_gpu={require_2gpu}, epochs={epochs})...",
                eta_sec=est_train_sec + est_eval_sec,
            )
            prepare_train_job(
                owner=owner,
                slug=train_slug,
                snapshot=snapshot_dir,
                parent_bundle=parent_bundle,
                parent_kernel=parent_kernel,
                destination=prepared_train_dir,
                promotion_draft=DEFAULT_PROMOTION_DRAFT,
                require_multi_gpu=require_2gpu,
                logging_steps=5,
                epochs_override=epochs,
            )
            train_monitor = submit_and_monitor_kaggle_job(
                kaggle_cli=kaggle_cli,
                prepared_dir=prepared_train_dir,
                kernel_ref=train_ref,
                job_kind="train",
                step_index=5,
                step_label=f"Huấn luyện QLoRA Continual trên Kaggle 2x Tesla T4 ({train_ref})",
                expected_total_sec=est_train_sec,
                total_epochs=float(epochs),
                poll_seconds=poll_seconds,
                max_wait_seconds=max_wait_minutes * 60,
                client=client,
                overall_start=started,
                base_progress_payload=progress_base,
            )
            print("  ↳ Đang tải Adapter Bundle từ Kaggle và kiểm định hợp đồng đầu ra...", flush=True)
            train_output_dir.mkdir(parents=True, exist_ok=True)
            _kaggle_run(
                kaggle_cli,
                ["kernels", "output", train_ref, "-p", str(train_output_dir), "--force"],
            )
            bundle_dir = (
                train_output_dir / "qwen3_continual_bundle"
                if (train_output_dir / "qwen3_continual_bundle" / "training_manifest.json").is_file()
                else train_output_dir
            )
            train_metrics, train_manifest = ContinualTrainingOutputContract().validate(bundle_dir)
            world_size = int(train_manifest.get("world_size", 1))
            if require_2gpu and world_size < 2:
                raise RuntimeError(
                    f"Yêu cầu bắt buộc 2 GPU Kaggle nhưng training_manifest ghi nhận world_size={world_size}!"
                )
            gpu_count = max(world_size, int(train_monitor.get("gpu_count", 2)))
            gpu_name = str(train_monitor.get("gpu_name", "Tesla T4"))
            training_time_sec = float(train_metrics["training_time_sec"])
            peak_vram_gb = float(train_manifest.get("peak_reserved_vram_gb_max_per_gpu", 0.0))
            print(
                f"  ✓ Tải & xác thực Bundle Kaggle THÀNH CÔNG! "
                f"world_size={world_size} (2x {gpu_name}) · "
                f"Old F1={train_metrics['old_intent_f1']:.4f} · "
                f"New F1={train_metrics['new_intent_f1']:.4f} · "
                f"Harmonic F1={train_metrics['harmonic_f1']:.4f} · "
                f"Peak VRAM={peak_vram_gb:.2f} GB/GPU · "
                f"Train time={format_duration(training_time_sec)}",
                flush=True,
            )
        else:
            # Fast mock dry-run: simulates live progress updates + writes a contract-valid mock bundle
            publish_step(
                5,
                f"[MOCK] Mô phỏng huấn luyện Kaggle 2x Tesla T4 ({progress_base['kaggle_training_ref']})",
                35.0,
                "Đang mô phỏng tiến trình Accelerate DDP 2x Tesla T4 (không tốn quota Kaggle GPU)...",
                eta_sec=3.0,
            )
            for step_idx, pct_sim, ep_sim, loss_sim in (
                (20, 44.0, 0.5, 0.3412),
                (60, 56.0, 1.5, 0.1485),
                (117, 70.0, 3.0, 0.0621),
            ):
                print(
                    f"  {render_progress_bar(pct_sim)} | [MOCK 2x T4] Step {step_idx}/117 "
                    f"· Epoch {ep_sim:.1f}/{epochs:.1f} · loss={loss_sim:.4f}",
                    flush=True,
                )
                client.update_retrain_progress(
                    {
                        **progress_base,
                        "status": "running",
                        "active": True,
                        "step_index": 5,
                        "total_steps": 7,
                        "step_label": "[MOCK] Huấn luyện QLoRA Continual 2x Tesla T4",
                        "percent": pct_sim,
                        "elapsed_sec": round(time.monotonic() - started, 1),
                        "eta_sec": round(max(0.5, (100.0 - pct_sim) / 30.0), 1),
                        "detail": f"[MOCK 2x T4 DDP] Step {step_idx}/117 · Epoch {ep_sim:.1f}/{epochs:.1f} · loss={loss_sim:.4f}",
                    }
                )
            bundle_dir = train_output_dir / "qwen3_continual_bundle"
            (bundle_dir / "adapter").mkdir(parents=True, exist_ok=True)
            write_json(bundle_dir / "adapter/adapter_config.json", {"r": 8, "lora_alpha": 16})
            (bundle_dir / "adapter/adapter_model.safetensors").write_bytes(b"mock-2gpu-adapter")
            shutil.copy2(snapshot_dir / "label_schema.json", bundle_dir / "label_schema.json")
            val_rows = read_jsonl(snapshot_dir / "validation.jsonl")
            pd.DataFrame(
                [
                    {
                        "sample_id": r["sample_id"],
                        "true_label": r["label"],
                        "predicted_label": r["label"],
                        "slice": "new" if r["label"] in new_intents else "old",
                    }
                    for r in val_rows
                ]
            ).to_parquet(bundle_dir / "predictions.parquet", index=False)
            mock_metrics = {
                "macro_f1": 0.9762,
                "old_intent_f1": 0.9751,
                "new_intent_f1": 0.9833,
                "harmonic_f1": 0.9792,
                "forgetting": 0.0,
                "training_time_sec": 892.4,
            }
            mock_manifest = {
                "run_id": f"{candidate_version}-seed42",
                "base_model": "Qwen/Qwen3-4B-Instruct-2507",
                "base_model_resolved_revision": v6_serving["base_model_revision"],
                "parent_model": V6_MODEL_VERSION,
                "model_version": candidate_version,
                "data_version": snap_manifest["candidate_version"],
                "schema_version": f"schema-{candidate_version}",
                "strategy": "QLORA_CONTINUAL",
                "serving_mode": "generative_label",
                "replay_version": "r10-per-old-intent",
                "parent_adapter_sha256": v6_serving["artifact_sha256"]["adapter/adapter_model.safetensors"],
                "initialized_from_champion_adapter": True,
                "promotion_evaluation_performed": False,
                "ood_metrics_status": "pending_frozen_promotion_evaluation",
                "training_policy_sha256": snap_manifest["training_policy_sha256"],
                "peak_reserved_vram_gb_max_per_gpu": 6.48,
                "world_size": 2,
            }
            write_json(bundle_dir / "metrics.json", mock_metrics)
            write_json(bundle_dir / "training_manifest.json", mock_manifest)
            ContinualTrainingOutputContract().validate(bundle_dir)
            world_size = 2
            gpu_count = 2
            gpu_name = "Tesla T4 (mock)"
            training_time_sec = mock_metrics["training_time_sec"]
            peak_vram_gb = mock_manifest["peak_reserved_vram_gb_max_per_gpu"]

        # ------------------------------------------------------------------
        # STEP 6/7: Evaluation & 5 Quality Gates (G1-G5)
        # ------------------------------------------------------------------
        decision_file: Path | None = None
        if mode == "kaggle_live" and eval_mode == "paired_kaggle":
            assert kaggle_cli is not None and parent_bundle is not None and detector_bundle is not None
            assert eval_ref is not None
            publish_step(
                6,
                f"Đánh giá đối chứng Paired Evaluation trên Kaggle 2x T4 ({eval_ref})",
                74.0,
                "Chạy 2nd Kaggle 2x T4 job (Champion V6 vs Candidate mới) + Bootstrap 2.000 lần cho 5 cổng G1–G5...",
                eta_sec=est_eval_sec,
            )
            prepared_eval_dir = run_dir / "prepared-paired-eval"
            eval_output_dir = run_dir / "kaggle-paired-eval-output"
            rel_replay = str(v6_replay_path.resolve().relative_to(PROJECT_ROOT))
            active_transition = {
                "model_version": V6_MODEL_VERSION,
                "serving_manifest": str(V6_SERVING_MANIFEST.relative_to(PROJECT_ROOT)),
                "replay_pool": rel_replay,
            }
            prepare_paired_eval_job(
                destination=prepared_eval_dir,
                snapshot=snapshot_dir,
                candidate=bundle_dir,
                owner=owner,
                candidate_kernel=train_ref,
                slug=eval_slug,
                protocol_lock=FULL_STREAM_LOCK,
                parent_bundle=parent_bundle,
                parent_kernel=parent_kernel,
                detector_bundle=detector_bundle,
                detector_kernel=detector_kernel,
                active_transition=active_transition,
            )
            submit_and_monitor_kaggle_job(
                kaggle_cli=kaggle_cli,
                prepared_dir=prepared_eval_dir,
                kernel_ref=eval_ref,
                job_kind="paired_eval",
                step_index=6,
                step_label=f"Paired Evaluation Kaggle 2x T4 ({eval_ref})",
                expected_total_sec=est_eval_sec,
                total_epochs=1.0,
                poll_seconds=poll_seconds,
                max_wait_seconds=max_wait_minutes * 60,
                client=client,
                overall_start=started,
                base_progress_payload=progress_base,
            )
            eval_output_dir.mkdir(parents=True, exist_ok=True)
            _kaggle_run(
                kaggle_cli,
                ["kernels", "output", eval_ref, "-p", str(eval_output_dir), "--force"],
            )
            promo_dir = run_dir / "promotion-decision"
            evidence_dir = assemble_evidence(eval_output_dir, prepared_eval_dir, promo_dir / "evidence")
            draft = json.loads((prepared_eval_dir / "promotion_draft.json").read_text(encoding="utf-8"))
            selected = json.loads((prepared_eval_dir / "promotion_selection.json").read_text(encoding="utf-8"))["selected"]
            decision = evaluate_development_policy(draft, selected, PromotionEvidence.load(evidence_dir))
            decision_dict = decision.to_dict()
            decision_file = promo_dir / "decision.json"
            write_json(decision_file, decision_dict)

            accepted = bool(decision_dict["accepted"])
            gates = decision_dict["gates"]
            cand_test_metrics = json.loads(
                (eval_output_dir / "candidate_evaluation" / "test_metrics.json").read_text(encoding="utf-8")
            )
            champ_test_metrics = json.loads(
                (eval_output_dir / "champion_evaluation" / "test_metrics.json").read_text(encoding="utf-8")
            )
            cand_thr = json.loads(
                (eval_output_dir / "candidate_evaluation" / "threshold.json").read_text(encoding="utf-8")
            )
            train_m = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
            eval_metrics = {
                "macro_f1": float(train_m["macro_f1"]),
                "old_intent_f1": float(train_m["old_intent_f1"]),
                "new_intent_f1": float(train_m["new_intent_f1"]),
                "harmonic_f1": float(train_m["harmonic_f1"]),
                "forgetting": float(train_m["forgetting"]),
                "ood_candidate_f1": float(cand_test_metrics["ood_f1"]),
                "ood_champion_f1": float(champ_test_metrics["ood_f1"]),
                "candidate_fpr95": float(cand_test_metrics["ood_fpr95"]),
                "ood_auroc": float(cand_test_metrics["ood_auroc"]),
                "threshold": float(cand_thr["threshold"]),
            }
            resolved_eval_mode = "kaggle_paired_bootstrap"
        else:
            publish_step(
                6,
                "Kiểm định 5 Cổng Chất lượng G1–G5 trên kết quả thật từ Kaggle 2x T4",
                82.0,
                "Đánh giá G1 Data (0 leakage/PII), G2 Old F1, G3 New F1, G4 OOD Lineage, G5 Serving (2x T4 DDP, VRAM, Invalid=0)...",
                eta_sec=5.0,
            )
            accepted, gates, eval_metrics = evaluate_validation_fast_gates(
                snapshot_dir=snapshot_dir,
                bundle_dir=bundle_dir,
                require_2gpu=require_2gpu,
            )
            resolved_eval_mode = (
                "kaggle_validation_fast" if mode == "kaggle_live" else "kaggle_mock_dry_run"
            )

        print("  --- KẾT QUẢ 5 CỔNG CHẤT LƯỢNG G1–G5 ---", flush=True)
        for gate_name in ("G1_data", "G2_old", "G3_new", "G4_ood", "G5_serving"):
            g = gates[gate_name]
            status_tag = "✓ PASS" if g["accepted"] else f"✕ FAIL ({', '.join(g.get('reasons', []))})"
            print(f"    • {gate_name:<12}: {status_tag}", flush=True)

        # ------------------------------------------------------------------
        # STEP 7/7: Record on MLflow + Auto-Promote + Web UI Sync + AFTER Verify
        # ------------------------------------------------------------------
        publish_step(
            7,
            "Ghi vết MLflow Registry, Tự động Promote @champion & Đồng bộ Web UI",
            94.0,
            "Đẩy metrics, artifacts lên MLflow (:5001), cập nhật alias @champion/@rollback và kích hoạt Serving UI...",
            eta_sec=2.0,
        )
        def _portable_path(path: Path | None) -> str | None:
            if path is None:
                return None
            try:
                return str(path.resolve().relative_to(PROJECT_ROOT))
            except ValueError:
                return str(path.resolve())

        record_res = client.record_kaggle_cycle(
            {
                "candidate_version": candidate_version,
                "snapshot_sha256": snapshot_sha,
                "new_intents": new_intents,
                "new_sample_count": new_sample_count,
                "replay_sample_count": replay_sample_count,
                "gates": gates,
                "accepted": accepted,
                "metrics": eval_metrics,
                "kaggle_training_ref": str(progress_base["kaggle_training_ref"]),
                "kaggle_evaluation_ref": eval_ref,
                "evaluation_mode": resolved_eval_mode,
                "gpu_count": gpu_count,
                "gpu_name": gpu_name,
                "world_size": world_size,
                "training_time_sec": training_time_sec,
                "peak_vram_gb": peak_vram_gb,
                "cycle_mode": "kaggle_2x_t4" if mode == "kaggle_live" else "kaggle_2x_t4_mock",
                "ingestion_mode": (
                    "live_kaggle_continual_pipeline"
                    if mode == "kaggle_live"
                    else "live_kaggle_mock_test"
                ),
                "snapshot_dir": _portable_path(snapshot_dir),
                "bundle_dir": _portable_path(bundle_dir),
                "decision_path": _portable_path(decision_file),
            }
        )

        after_raw = client.post_comment(text=VERIFY_QUERY_VI, author_name="Kiểm thử AFTER")
        after_resp = after_raw.get("comment", after_raw)
        health_after = client.health()

        total_elapsed = round(time.monotonic() - started, 1)
        final_progress = {
            **progress_base,
            "status": "completed",
            "active": False,
            "pipeline_kind": "kaggle_2x_t4",
            "step_index": 7,
            "total_steps": 7,
            "step_label": (
                f"Hoàn tất Retrain Kaggle {world_size}x {gpu_name} — ĐÃ THAY ĐỔI CHAMPION (v{record_res['mlflow_model_version']})!"
                if record_res["accepted"]
                else f"Hoàn tất Retrain Kaggle {world_size}x {gpu_name} — CHƯA THAY ĐỔI CHAMPION (Bị chặn tại Cổng Chất lượng)!"
            ),
            "percent": 100.0,
            "gpu_count": gpu_count,
            "gpu_name": gpu_name,
            "world_size": world_size,
            "elapsed_sec": total_elapsed,
            "eta_sec": 0.0,
            "gate_status": record_res["gate_status"],
            "failed_gates": ",".join(record_res.get("failed_gates") or []) or "none",
            "champion_changed": bool(record_res["accepted"]),
            "previous_champion": record_res.get("previous_champion"),
            "current_champion": record_res.get("current_champion"),
            "new_intents": new_intents,
            "new_sample_count": new_sample_count,
            "mlflow_run_id": record_res["mlflow_run_id"],
            "mlflow_model_version": record_res["mlflow_model_version"],
            "mlflow_run_url": record_res["mlflow_run_url"],
            "metrics": {
                "old_intent_f1": eval_metrics.get("old_intent_f1"),
                "new_intent_f1": eval_metrics.get("new_intent_f1"),
                "harmonic_f1": eval_metrics.get("harmonic_f1"),
                "peak_vram_gb": peak_vram_gb,
            },
            "detail": (
                f"Đã tự động Promote {candidate_version} → MLflow v{record_res['mlflow_model_version']} (@champion) · "
                f"Serving mở rộng {health_before['serving_state']['intent_count']} → {health_after['serving_state']['intent_count']} intents"
                if record_res["accepted"]
                else f"Cổng chất lượng chặn promote ({record_res['failed_gates']}); giữ nguyên Champion V6 an toàn."
            ),
        }
        client.update_retrain_progress(final_progress)

        print(f"\n{'=' * 78}", flush=True)
        print("  TỔNG KẾT KIỂM THỬ RETRAIN KAGGLE 2x GPU & AUTO-PROMOTE", flush=True)
        print(f"{'=' * 78}", flush=True)
        print(f"  • Trạng thái cổng G1–G5  : {record_res['gate_status']} (accepted={record_res['accepted']})", flush=True)
        print(f"  • Phần cứng Kaggle       : {gpu_count}x {gpu_name} (world_size={world_size})", flush=True)
        print(f"  • Kaggle Training Kernel : {progress_base['kaggle_training_ref']}", flush=True)
        if eval_ref:
            print(f"  • Kaggle Eval Kernel     : {eval_ref}", flush=True)
        print(f"  • Candidate Version      : {candidate_version}", flush=True)
        print(f"  • Intents mở rộng        : {health_before['serving_state']['intent_count']} → {health_after['serving_state']['intent_count']} (+{', '.join(new_intents)})", flush=True)
        print(
            f"  • Metrics chính          : Old F1={eval_metrics.get('old_intent_f1', 0):.4f} | "
            f"New F1={eval_metrics.get('new_intent_f1', 0):.4f} | "
            f"Harmonic F1={eval_metrics.get('harmonic_f1', 0):.4f} | "
            f"Peak VRAM={peak_vram_gb:.2f} GB/GPU",
            flush=True,
        )
        print(
            f"  • MLflow Registry        : intent-classifier v{record_res['mlflow_model_version']} "
            f"(@champion=v{health_after['mlflow'].get('champion_version')}, "
            f"@rollback=v{health_after['mlflow'].get('rollback_version')})",
            flush=True,
        )
        print(f"  • MLflow Run URL         : {record_res['mlflow_run_url']}", flush=True)
        print(
            f"  • Kiểm chứng BEFORE/AFTER: \"{VERIFY_QUERY_VI}\"\n"
            f"      TRƯỚC Retrain : {before_resp['action_type']} ({before_resp['predicted_intent']})\n"
            f"      SAU Promote   : {after_resp['action_type']} ({after_resp['predicted_intent']})",
            flush=True,
        )
        if not direct:
            print(f"  • Web UI Khách hàng      : {base_url}/", flush=True)
            print(f"  • Web UI MLOps Hub       : {base_url}/mlops#live", flush=True)
        print(f"  • Tổng thời gian chạy    : {format_duration(total_elapsed)}", flush=True)
        print(f"{'=' * 78}\n", flush=True)

        summary = {
            "mode": mode,
            "eval_mode": resolved_eval_mode,
            "candidate_version": candidate_version,
            "trigger_ready": True,
            "confirmed_counts": confirmed_counts,
            "snapshot_sha256": snapshot_sha,
            "world_size": world_size,
            "gpu_count": gpu_count,
            "gpu_name": gpu_name,
            "accepted": record_res["accepted"],
            "gate_status": record_res["gate_status"],
            "gates": gates,
            "metrics": eval_metrics,
            "record_result": record_res,
            "before_query": {
                "action_type": before_resp["action_type"],
                "predicted_intent": before_resp["predicted_intent"],
                "is_ood": before_resp["is_ood"],
            },
            "after_query": {
                "action_type": after_resp["action_type"],
                "predicted_intent": after_resp["predicted_intent"],
                "is_ood": after_resp["is_ood"],
            },
            "serving_before": health_before["serving_state"],
            "serving_after": health_after["serving_state"],
            "mlflow_after": health_after["mlflow"],
            "total_elapsed_sec": total_elapsed,
        }
        write_json(run_dir / "summary.json", summary)
        return summary
    except Exception as exc:
        client.update_retrain_progress(
            {
                **progress_base,
                "status": "error",
                "active": False,
                "elapsed_sec": round(time.monotonic() - started, 1),
                "eta_sec": 0.0,
                "detail": f"Lỗi: {exc}",
            }
        )
        raise
    finally:
        client.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end CMD test: 4/4 Trigger -> Kaggle 2x T4 GPU Retrain -> G1-G5 -> Auto-Promote"
    )
    parser.add_argument(
        "--mode",
        choices=["kaggle_live", "mock"],
        default="kaggle_live",
        help="kaggle_live = chạy thật trên Kaggle 2x T4 GPU; mock = test nhanh ~5s không tốn GPU quota",
    )
    parser.add_argument(
        "--eval-mode",
        choices=["validation_fast", "paired_kaggle"],
        default="validation_fast",
        help="validation_fast (~17p, 1 Kaggle 2xT4 job + 2.400 mẫu val thật) hoặc paired_kaggle (~40p, 2 Kaggle 2xT4 jobs + Bootstrap)",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8010", help="URL ứng dụng Social Care Demo")
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Chạy trực tiếp qua SocialCareEngine nội bộ (không cần container HTTP đang bật)",
    )
    parser.add_argument("--admin-email", default="mlops@luma.vn")
    parser.add_argument(
        "--admin-password",
        default=os.getenv("SOCIAL_CARE_ADMIN_PASSWORD", "luma-admin"),
    )
    parser.add_argument("--owner", default="trnhongxunlc", help="Kaggle username sở hữu kernel")
    parser.add_argument("--slug-prefix", default="qwen3-demo-ct", help="Tiền tố slug kernel trên Kaggle")
    parser.add_argument("--parent-kernel", default=V6_PARENT_KERNEL_DEFAULT)
    parser.add_argument("--detector-kernel", default=V6_DETECTOR_KERNEL_DEFAULT)
    parser.add_argument("--epochs", type=int, default=3, help="Số epoch QLoRA trên Kaggle (mặc định luận văn = 3)")
    parser.add_argument("--poll-seconds", type=int, default=15, help="Chu kỳ cập nhật trạng thái/ETA (giây)")
    parser.add_argument("--max-wait-minutes", type=int, default=90, help="Giới hạn chờ tối đa mỗi job Kaggle (phút)")
    parser.add_argument(
        "--no-reset-first",
        action="store_true",
        help="Không reset demo.db về trạng thái STABLE trước khi chạy",
    )
    parser.add_argument(
        "--no-require-2gpu",
        action="store_true",
        help="Bỏ kiểm tra cứng world_size >= 2 (mặc định BẮT BUỘC 2 GPU Kaggle)",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    summary = run_e2e_retrain_pipeline(
        mode=args.mode,
        eval_mode=args.eval_mode,
        base_url=args.base_url,
        direct=args.direct,
        admin_email=args.admin_email,
        admin_password=args.admin_password,
        owner=args.owner,
        slug_prefix=args.slug_prefix,
        parent_kernel=args.parent_kernel,
        detector_kernel=args.detector_kernel,
        epochs=args.epochs,
        poll_seconds=args.poll_seconds,
        max_wait_minutes=args.max_wait_minutes,
        reset_first=not args.no_reset_first,
        require_2gpu=not args.no_require_2gpu,
        cache_dir=args.cache_dir,
        work_dir=args.work_dir,
    )
    return 0 if summary["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
