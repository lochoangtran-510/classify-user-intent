"""Isolated CPU-only Social Care server for Playwright browser E2E testing."""
from __future__ import annotations

import sys
from pathlib import Path

import uvicorn

from apps.social_care.main import create_app
from intent_mlops.social_care.engine import SocialCareEngine

workspace = Path(sys.argv[1]).resolve()
port = int(sys.argv[2])

engine = SocialCareEngine(
    db_path=workspace / "demo.db",
    mlflow_tracking_uri=f"sqlite:///{workspace / 'mlflow.db'}",
    mlflow_artifact_root=workspace / "mlartifacts",
    enable_online_translation=False,
    enable_modal_remote=False,
    prefer_fastembed=False,
)
app = create_app(engine=engine, auto_seed_if_empty=False, enforce_rbac=True)

uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")
