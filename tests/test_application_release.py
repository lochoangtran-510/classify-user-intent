from __future__ import annotations

import json

import pytest

from intent_mlops.deployment.application import (
    ApplicationReleaseManager,
    prepare_application_release,
)


def release(tmp_path, name, model):
    digest = "sha256:" + name * 64
    proof = tmp_path / (name + "-proof.json")
    proof.write_text(json.dumps({"status": "passed", "image_id": digest}))
    return prepare_application_release(tmp_path / (name + ".json"), image=digest, evidence=proof,
        metadata={"commit": "fixture"}, model_files=[model])


def test_failed_application_release_rolls_back_code_and_keeps_new_data(tmp_path):
    model = tmp_path / "model-manifest.json"
    model.write_text('{"version":"frozen"}')
    old, new = release(tmp_path, "a", model), release(tmp_path, "b", model)
    manager = ApplicationReleaseManager(tmp_path / "ledger")
    deployed, data = [], []

    def deploy(image):
        deployed.append(image)
        if image == new["image"]:
            data.append({"id": "new-user-action", "receipt": "stable"})

    manager.activate(old, deploy=deploy, ready=lambda: None)

    def failed_ready():
        if deployed[-1] == new["image"]:
            raise RuntimeError("injected release failure")

    with pytest.raises(RuntimeError):
        manager.activate(new, deploy=deploy, ready=failed_ready)
    assert deployed == [old["image"], new["image"], old["image"]]
    assert data == [{"id": "new-user-action", "receipt": "stable"}]
    assert manager.state()["active"] == old
    manager.activate(new, deploy=deploy, ready=lambda: None)
    manager.rollback(deploy=deploy, ready=lambda: None)
    assert manager.state()["active"] == old and data
    assert model.read_text() == '{"version":"frozen"}'


def test_release_blocks_mutable_images_evidence_mismatch_and_changed_model(tmp_path):
    model = tmp_path / "model.json"
    model.write_text("frozen")
    first = release(tmp_path, "a", model)
    manager = ApplicationReleaseManager(tmp_path / "ledger")
    with pytest.raises(ValueError, match="immutable"):
        prepare_application_release(tmp_path / "bad.json", image="latest", evidence=tmp_path / "a-proof.json", metadata={}, model_files=[model])
    with pytest.raises(ValueError, match="exact image"):
        prepare_application_release(tmp_path / "bad.json", image="sha256:" + "b" * 64, evidence=tmp_path / "a-proof.json", metadata={}, model_files=[model])
    model.write_text("changed")
    calls = []
    with pytest.raises(ValueError, match="model/config"):
        manager.activate(first, deploy=calls.append, ready=lambda: None)
    assert calls == []
