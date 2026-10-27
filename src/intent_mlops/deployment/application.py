"""Application releases are independent of model promotion and never restore user data."""
from __future__ import annotations

import json
import re
from pathlib import Path

from intent_mlops.assistant.operations import atomic_json, sha256
from intent_mlops.orchestration.local_jobs import job_lock

IMAGE = re.compile(r"(?:sha256:[0-9a-f]{64}|[A-Za-z0-9_./:-]+@sha256:[0-9a-f]{64})")


def prepare_application_release(destination, *, image, evidence, metadata, model_files):
    if not IMAGE.fullmatch(image):
        raise ValueError("A tested, immutable image digest is required")
    proof = json.loads(Path(evidence).read_text())
    if proof.get("status") != "passed" or proof.get("image_id") != image:
        raise ValueError("Test evidence does not match this exact image")
    manifest = {"schema": "luma-application-release-v1", "image": image, "metadata": metadata,
                "evidence_sha256": sha256(evidence), "evidence": str(Path(evidence).resolve()),
                "model_files": {str(Path(path).resolve()): sha256(path) for path in model_files}}
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Release manifest must be new")
    atomic_json(destination, manifest)
    return manifest


class ApplicationReleaseManager:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state_path = self.directory / "state.json"

    def state(self):
        return json.loads(self.state_path.read_text()) if self.state_path.exists() else {"active": None, "previous": None}

    @staticmethod
    def verify(manifest):
        if manifest.get("schema") != "luma-application-release-v1" or not IMAGE.fullmatch(manifest["image"]):
            raise ValueError("Invalid release manifest")
        if sha256(manifest["evidence"]) != manifest["evidence_sha256"]:
            raise ValueError("Release evidence checksum mismatch")
        for path, digest in manifest["model_files"].items():
            if sha256(path) != digest:
                raise ValueError("Frozen model/config changed outside application release")

    def activate(self, manifest, *, deploy, ready):
        with job_lock(self.directory / "application.lock"):
            self.verify(manifest)
            previous = self.state()
            active = previous["active"]
            if active and active["model_files"] != manifest["model_files"]:
                raise ValueError("Application CD cannot change model identity")
            intent = {"status": "DEPLOYING", "target": manifest, "previous": active}
            atomic_json(self.directory / "operation.json", intent)
            try:
                deploy(manifest["image"])
                ready()
                self.verify(manifest)
            except Exception:
                intent["status"] = "FAILED"
                atomic_json(self.directory / "operation.json", intent)
                if active:
                    self.verify(active)
                    deploy(active["image"])
                    ready()
                    atomic_json(self.directory / "operation.json", {**intent, "status": "ROLLED_BACK"})
                raise
            state = {"active": manifest, "previous": active}
            atomic_json(self.state_path, state)
            atomic_json(self.directory / "operation.json", {**intent, "status": "ACTIVE"})
            return state

    def rollback(self, *, deploy, ready):
        with job_lock(self.directory / "application.lock"):
            state = self.state()
            if not state["previous"]:
                raise ValueError("No verified previous application release")
            target = state["previous"]
            self.verify(target)
            if state["active"]["model_files"] != target["model_files"]:
                raise ValueError("Rollback cannot change the frozen model")
            atomic_json(self.directory / "operation.json", {"status": "ROLLING_BACK", "target": target})
            deploy(target["image"])
            ready()
            self.verify(target)
            state = {"active": target, "previous": state["active"]}
            atomic_json(self.state_path, state)
            atomic_json(self.directory / "operation.json", {"status": "ROLLED_BACK", "target": target})
            return state
