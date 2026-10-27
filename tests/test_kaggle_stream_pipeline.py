from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

import pytest

from pipelines.run_kaggle_qwen3_stream import prepare_job


def test_stream_payload_excludes_oracle_and_pins_frozen_artifacts(tmp_path: Path, stage0_bundles) -> None:
    parent, detector = stage0_bundles
    prepare_job(tmp_path, owner="owner", slug="stream-test", limit=10,
                parent_bundle=parent, detector_bundle=detector)
    config = json.loads((tmp_path / "resolved_config.json").read_text())
    public = zlib.decompress(base64.b64decode(config["public_stream_zlib_base64"])).decode()
    assert all(set(json.loads(line)) == {"event_id", "text", "timestamp"}
               for line in public.splitlines())
    assert "intent_to_origin_stage" not in config["data"]
    assert "calibration" not in config
    assert config["mode"] == "stream_inference"
    assert len(config["frozen_detector"]["artifact_sha256"]) == 3
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert metadata["is_private"] == "true"
    assert len(metadata["kernel_sources"]) == 2
    compile((tmp_path / "qwen3_stream.py").read_text(), "stream", "exec")
    with pytest.raises(ValueError, match="Stage-1"):
        prepare_job(tmp_path, owner="trnhongxunlc", slug="stream-test", limit=2001)
