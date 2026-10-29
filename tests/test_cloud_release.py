import hashlib
import io
import json
import tarfile

import pytest

from pipelines.luma_cloud_release import check_artifact, equivalent_image


def test_artifact_binds_smoke_scan_and_archive_and_blocks_findings(tmp_path):
    config = json.dumps({"rootfs": {"type": "layers", "diff_ids": ["frozen"]},
                         "config": {"User": "1000"}, "os": "linux", "architecture": "amd64"}).encode()
    image = "sha256:" + hashlib.sha256(config).hexdigest()
    (tmp_path / "image-evidence.json").write_text(json.dumps({"status": "passed", "image_id": image}))
    scan = {"Metadata": {"ImageID": image}, "Results": [{"Target": "runtime", "Vulnerabilities": []}]}
    (tmp_path / "image-scan.json").write_text(json.dumps(scan))
    with tarfile.open(tmp_path / "image.tar.gz", "w:gz") as tar:
        for name, content in [("config.json", config), ("manifest.json", json.dumps([
                {"Config": "config.json", "RepoTags": ["test:ci"]}]).encode())]:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))
    assert check_artifact(tmp_path)[0]["image_id"] == image
    scan["Results"][0]["Vulnerabilities"] = [{"Severity": "HIGH"}]
    (tmp_path / "image-scan.json").write_text(json.dumps(scan))
    with pytest.raises(ValueError, match="vulnerabilities"):
        check_artifact(tmp_path)
    scan["Results"][0]["Vulnerabilities"] = []
    scan["Metadata"]["ImageID"] = "sha256:" + "b" * 64
    (tmp_path / "image-scan.json").write_text(json.dumps(scan))
    with pytest.raises(ValueError, match="identity"):
        check_artifact(tmp_path)


def test_normalized_image_must_retain_all_runtime_config_and_layers():
    archived = {"rootfs": {"type": "layers", "diff_ids": ["one", "two"]}, "config": {"User": "1000", "Env": ["MODEL=frozen"]},
                "os": "linux", "architecture": "amd64"}
    imported = {"RootFS": {"Type": "layers", "Layers": ["one", "two"]}, "Config": archived["config"], "Os": "linux", "Architecture": "amd64"}
    assert equivalent_image(imported, archived)
    assert not equivalent_image({**imported, "Config": {"User": "0"}}, archived)
    assert not equivalent_image({**imported, "RootFS": {"Type": "layers", "Layers": ["two", "one"]}}, archived)
    assert not equivalent_image({**imported, "RootFS": {"Type": "other", "Layers": ["one", "two"]}}, archived)
