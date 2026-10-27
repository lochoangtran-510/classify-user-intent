"""Protect the VM rehearsal boundary and ensure persisted data is never overwritten."""
import json
import stat
from unittest.mock import Mock

import pytest
import yaml

from intent_mlops.assistant.operations import database_inventory
from pipelines.luma_vm import prepare
from pipelines.luma_vm_evidence import Rehearsal

IMAGE = "sha256:" + "a" * 64


def test_prepare_separates_databases_and_keeps_credentials_private(tmp_path):
    root = tmp_path / "vm"
    result = prepare(root, IMAGE, IMAGE)
    assert result["mode"] == "mock" and result["cloud_resources"] is False
    assert stat.S_IMODE((root / "vm.env").stat().st_mode) == 0o600
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert (root / "secrets/gateway-client-secret").read_bytes() == b""
    config = yaml.safe_load((root / "config/application.yaml").read_text())
    assert config["paths"]["database"] == "/app/runtime/deployed/app.db"
    snapshot = root / "airflow/work/snapshots/demo.db"
    assert database_inventory(snapshot) == database_inventory(root / "app/app.db")
    inputs = json.loads((root / "airflow/work/inputs.json").read_text())
    assert inputs["remote_jobs_enabled"] is False
    before = (root / "vm.env").read_bytes()
    with pytest.raises(FileExistsError):
        prepare(root, IMAGE, IMAGE)
    assert (root / "vm.env").read_bytes() == before


@pytest.mark.parametrize("options", [
    {"app_image": "app:latest"}, {"http_port": 80}, {"http_port": 8582},
    {"workspace": "bad $path"},
])
def test_invalid_preparation_creates_no_workspace(tmp_path, options):
    args = {"workspace": tmp_path / "vm", "app_image": IMAGE, "airflow_image": IMAGE}
    args.update(options)
    with pytest.raises(ValueError):
        prepare(**args)
    assert not (tmp_path / "vm").exists()


def fixture_config(root):
    (root / "config").mkdir()
    (root / "config/application.yaml").write_text(yaml.safe_dump({
        "model": {"backend": "mock"}, "app": {"environment": "support-demo"}}))
    return {"services": {name: {"image": IMAGE, "volumes": [], "ports": []}
                         for name in ("assistant", "staff", "postgres", "airflow-init", "scheduler", "airflow-web")}}


@pytest.mark.parametrize("mutation", ["external_mount", "public_port", "gpu", "image", "secret", "real_model"])
def test_rehearsal_rejects_escape_from_mock_boundary(tmp_path, mutation):
    rehearsal = object.__new__(Rehearsal)
    rehearsal.root = tmp_path
    rehearsal.marker = {"app_image": IMAGE, "airflow_image": IMAGE}
    config = fixture_config(tmp_path)
    service = config["services"]["assistant"]
    if mutation == "external_mount":
        service["volumes"] = [{"type": "bind", "source": "/var/run/docker.sock"}]
    elif mutation == "public_port":
        service["ports"] = [{"host_ip": "0.0.0.0"}]
    elif mutation == "gpu":
        service["gpus"] = "all"
    elif mutation == "image":
        service["image"] = "app:latest"
    elif mutation == "secret":
        config["secrets"] = {"gateway": {"file": "/outside/credential"}}
    else:
        (tmp_path / "config/application.yaml").write_text("model: {backend: modal}\napp: {environment: support-demo}\n")
    with pytest.raises(ValueError):
        rehearsal.validate(config)


def test_cleanup_failure_cannot_be_reported_as_a_passing_rehearsal(tmp_path):
    rehearsal = object.__new__(Rehearsal)
    rehearsal.root = tmp_path
    rehearsal.compose = Mock(side_effect=RuntimeError("Docker unavailable"))
    with pytest.raises(RuntimeError):
        rehearsal.stop_and_report({"status": "passed"})
    report = json.loads((tmp_path / "evidence/vm-rehearsal.json").read_text())
    assert report == {"status": "failed", "services_stopped": False}
