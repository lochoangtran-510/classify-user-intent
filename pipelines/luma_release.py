"""Explicit local/operator CD for an image already validated by CI."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from intent_mlops.config import PROJECT_ROOT
from intent_mlops.deployment.application import (
    ApplicationReleaseManager,
    prepare_application_release,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("prepare")
    plan.add_argument("--image", required=True)
    plan.add_argument("--evidence", type=Path, required=True)
    plan.add_argument("--metadata", type=Path, required=True)
    plan.add_argument("--model-file", type=Path, action="append", required=True)
    plan.add_argument("--output", type=Path, required=True)
    for command in ("activate", "rollback"):
        action = sub.add_parser(command)
        action.add_argument("--ledger", type=Path, required=True)
        action.add_argument("--health-url", default="http://127.0.0.1:8004")
        if command == "activate":
            action.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_application_release(args.output, image=args.image, evidence=args.evidence,
            metadata=json.loads(args.metadata.read_text()), model_files=args.model_file)
    else:
        url = urlsplit(args.health_url)
        if url.scheme != "https" and url.hostname not in {"127.0.0.1", "localhost"}:
            raise ValueError("CD probes require HTTPS outside loopback")
        manager = ApplicationReleaseManager(args.ledger)

        def deploy(image):
            subprocess.run(["docker", "compose", "-f", str(PROJECT_ROOT / "compose.release.yaml"),
                "up", "--no-build", "--detach", "--wait", "--wait-timeout", "120"],
                env={**os.environ, "LUMA_RELEASE_IMAGE": image}, check=True)

        def ready():
            with httpx.Client(timeout=5, follow_redirects=False, trust_env=False) as client:
                result = client.get(args.health_url.rstrip("/") + "/ready").raise_for_status().json()
                if not result.get("manual"):
                    raise ValueError("Release cannot serve manual operations")
        result = manager.activate(json.loads(args.manifest.read_text()), deploy=deploy, ready=ready) if args.command == "activate" else manager.rollback(deploy=deploy, ready=ready)
    print(json.dumps({"status": "ok", "image": result.get("image", result.get("active", {}).get("image"))}))


if __name__ == "__main__":
    main()
