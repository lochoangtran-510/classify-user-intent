import base64
import hashlib
import json
from pathlib import Path

import pytest

from pipelines.luma_cloud_storage import upload_verify


def test_restore_download_pins_generation_and_never_overwrites(tmp_path):
    policy = json.loads(Path("configs/gcp_pilot.json").read_text())
    class FakeStorage:
        bucket = policy["bucket"]
        def inventory(self, **kwargs):
            return []
        def upload(self, name, data):
            self.name, self.data = name, data
            return {"bucket": self.bucket, "name": name, "generation": "41", "size": len(data),
                    "md5Hash": base64.b64encode(hashlib.md5(data, usedforsecurity=False).digest()).decode(),
                    "timeCreated": "2026-10-29T03:00:00Z"}
        def download(self, name, generation):
            assert name == self.name and generation == "41"
            return self.data
    source = tmp_path / "source"
    source.write_bytes(b"private fixture bundle")
    fake = FakeStorage()
    destination = tmp_path / "restore"
    report = upload_verify(fake, source, destination, policy)
    assert report["generation"] == "41" and report["status"] == "download_verified"
    assert "private fixture" not in json.dumps(report)
    assert (destination / "bundle.tar.gz").stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError, match="new"):
        upload_verify(fake, source, destination, policy)
    fake.download = lambda *_: b"corrupted"
    with pytest.raises(ValueError, match="checksum"):
        upload_verify(fake, source, tmp_path / "corrupt", policy)
