"""Demonstrate review lineage and operations with mock APIs in a new isolated workspace."""
from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import yaml

from apps.assistant.main import create_assistant_app
from intent_mlops.assistant.operations import atomic_json, backup_database, release_metadata, sha256
from intent_mlops.config import PROJECT_ROOT
from intent_mlops.deployment.manager import DeploymentManager
from intent_mlops.evaluation.quality_gate import QualityGate
from intent_mlops.orchestration.local_jobs import prepare_run, review_backlog_audit
from intent_mlops.orchestration.retraining import RetrainingOrchestrator
from intent_mlops.registry.local import LocalModelRegistry
from intent_mlops.training.fake_backend import FakeTrainingBackend
from intent_mlops.training.snapshot import SnapshotConfig, build_continual_training_snapshot


async def demonstrate(workspace, output):
    workspace, output = Path(workspace).resolve(), Path(output).resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load((PROJECT_ROOT / "configs/support_mock.yaml").read_text())
    config["paths"] = {key: str(workspace / key) for key in config["paths"]}
    config["paths"]["database"] = str(workspace / "app.db")
    config_path = workspace / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    app = create_assistant_app(config_path, demo_login=True)
    repo = app.state.container.repository
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://demo") as client:
        async def request(method, path, payload=None, token=None, key=None):
            headers = {"Authorization": "Bearer " + token} if token else {}
            if key:
                headers["Idempotency-Key"] = key
            response = await client.request(method, path, json=payload, headers=headers)
            response.raise_for_status()
            return response.json()

        async def login(profile):
            return (await request("POST", "/assistant/api/demo/login", {"profile_id": profile}))["access_token"]

        customer = await login("customer-linh")
        intake = await request("POST", "/assistant/api/requests", {"text": "Show my meetings"}, customer, "intake")
        activity = await request("POST", "/assistant/api/activities", {"request_id": intake["id"],
            "kind": "meeting_schedule", "parameters": {}, "confirmed": False}, customer, "activity")
        agent = await login("agent-mai")
        path = "/assistant/api/activities/" + activity["id"]
        proposal = {"intent": "pto_balance", "reason": "Synthetic user confirmed leave balance"}
        first = await request("POST", path + "/feedback", proposal, agent, "proposal")
        assert await request("POST", path + "/feedback", proposal, agent, "proposal") == first
        before = await request("GET", path, token=agent)
        event_id = before["lineage"]["event_id"]
        assert repo.complete_review(event_id, "pto_balance", datetime.now(UTC).isoformat(),
                                    review_result="NEW_INTENT", reviewed_by="fixture-reviewer")
        build_continual_training_snapshot(
            output_dir=workspace / "snapshot", repository=repo,
            champion_schema={"schema_version": "fixture-old", "intents": [{"id": 0, "name": "greeting", "domain": "small_talk"}]},
            parent_model={"model_version": "fixture-old"},
            confirmed_new_rows=[{"sample_id": event_id, "text": "Show my meetings", "label": "pto_balance"}],
            old_training_rows=[{"sample_id": "external-old", "text": "Hello", "label": "greeting"}],
            validation_pool=[{"sample_id": "v-old", "text": "Hi", "label": "greeting"},
                             {"sample_id": "v-new", "text": "Leave left", "label": "pto_balance"}],
            training_policy={"initialization": "champion_adapter"},
            config=SnapshotConfig("fixture-candidate", "fixture-data", "fixture-schema", 1, 1, 1,
                                  replay_oos_samples=0, min_validation_samples_per_new_intent=1))
        orchestrator = RetrainingOrchestrator(repo, FakeTrainingBackend(), QualityGate(.02, .8, .01),
            LocalModelRegistry(workspace / "mock-registry.json"), DeploymentManager(workspace / "mock-pointer.json"))
        orchestrator.execute(workspace / "snapshot", workspace / "candidate-1")
        orchestrator.execute(workspace / "snapshot", workspace / "candidate-2")
        orchestrator.rollback()
        after = await request("GET", path, token=agent)
        assert after["prediction"] == before["prediction"] and after["result"] == before["result"]
        assert len(after["lineage"]["snapshots"][0]["candidates"]) == 2
        operator = await login("operator-demo")
        metrics = await request("GET", "/assistant/api/operations", token=operator)
        release = release_metadata(app.state.container, config_path, commit="workspace-fixture", image_digest="not-an-image-release")
        db_snapshot = workspace / "audit.db"
        backup_database(repo.database_path, db_snapshot, release)
        atomic_json(workspace / "inputs.json", {"mode": "mock", "remote_jobs_enabled": False,
            "snapshot": "audit.db", "snapshot_sha256": sha256(db_snapshot), "release": release,
            "rules_version": "review-lineage-v2"})
        audit = review_backlog_audit(prepare_run(workspace, "lineage-audit"))
        report = {"mode": "CPU/mock", "serving_model_changed": False, "lineage": after["lineage"],
                  "operations": metrics, "audit": json.loads(Path(audit["artifact"]).read_text()),
                  "assertions": {"proposal_retry_stable": True, "prediction_unchanged": True,
                                 "business_result_unchanged": True, "candidate_count": 2,
                                 "pointer_after_rollback": orchestrator.deployment.read()["model_version"]}}
        atomic_json(output, report)
        return {"report": str(output), "sha256": sha256(output), "status": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(demonstrate(args.workspace, args.output)), indent=2))


if __name__ == "__main__":
    main()
