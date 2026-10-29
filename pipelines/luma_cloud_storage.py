"""Upload an immutable private recovery bundle and retrieve that exact GCS generation.

Uses short-lived gcloud credentials in memory. No token, raw DB or secret is printed.
The manifest is a small sanitized report; the bundle stays in a private directory.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from intent_mlops.deployment.cloud_guard import storage_check


class Storage:
    def __init__(self, bucket, *, gcloud="gcloud"):
        self.bucket = bucket
        self.gcloud = gcloud

    def request(self, path, *, data=None):
        token = subprocess.run([self.gcloud, "auth", "print-access-token"], check=True,
                               capture_output=True, text=True).stdout.strip()
        req = urllib.request.Request("https://storage.googleapis.com" + path, data=data,
                                     headers={"Authorization": "Bearer " + token,
                                              "Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=120) as response:
            return response.read()

    def inventory(self, *, soft_deleted=False):
        query = {"softDeleted": "true"} if soft_deleted else {"versions": "true"}
        result = []
        while True:
            page = json.loads(self.request(f"/storage/v1/b/{self.bucket}/o?" + urllib.parse.urlencode(query)))
            result.extend(page.get("items", []))
            if not page.get("nextPageToken"):
                return result
            query["pageToken"] = page["nextPageToken"]

    def upload(self, name, data):
        query = urllib.parse.urlencode({"uploadType": "media", "name": name, "ifGenerationMatch": 0})
        return json.loads(self.request(f"/upload/storage/v1/b/{self.bucket}/o?{query}", data=data))

    def download(self, name, generation):
        query = urllib.parse.urlencode({"alt": "media", "generation": generation,
                                       "ifGenerationMatch": generation})
        return self.request(f"/storage/v1/b/{self.bucket}/o/{urllib.parse.quote(name, safe='')}?{query}")


def upload_verify(client, source, destination, policy):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise ValueError("Download verification directory must be new")
    if client.bucket != policy["bucket"]:
        raise ValueError("Wrong pilot bucket")
    # Include retained versions/soft deletes in the cap, not just live object size.
    objects = client.inventory() + client.inventory(soft_deleted=True)
    snapshots = [o for o in objects if o["name"].startswith("snapshots/")]
    latest = max((o["timeCreated"] for o in snapshots), default=None)
    storage_check(policy, objects, source.stat().st_size, snapshots=len(snapshots), last_backup_at=latest)
    data = source.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    name = "snapshots/" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + sha + ".tar.gz"
    uploaded = client.upload(name, data)
    if (uploaded.get("bucket") != client.bucket or uploaded.get("name") != name
            or not str(uploaded.get("generation", "")).isdigit()
            or int(uploaded.get("size", -1)) != len(data)):
        raise ValueError("Unexpected GCS upload identity")
    md5 = base64.b64encode(hashlib.md5(data, usedforsecurity=False).digest()).decode()
    if uploaded.get("md5Hash") != md5:
        raise ValueError("GCS checksum differs from local bundle")
    generation = uploaded["generation"]
    downloaded = client.download(name, generation)
    if hashlib.sha256(downloaded).hexdigest() != sha:
        raise ValueError("Downloaded generation checksum mismatch")
    destination.mkdir(mode=0o700, parents=True)
    fd = os.open(destination / "bundle.tar.gz", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(downloaded)
    report = {"schema": "luma-gcs-generation-v1", "status": "download_verified",
              "object_uri": f"gs://{client.bucket}/{name}", "generation": generation,
              "sha256": sha, "gcs_md5": md5, "size": len(data),
              "uploaded_at": uploaded["timeCreated"], "verified_at": datetime.now(UTC).isoformat(),
              "stored_bytes_before": sum(int(o["size"]) for o in objects),
              "limits": "Transport/checksum verified; database and service restore are separate required checks"}
    (destination / "generation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--gcloud", default="gcloud")
    args = parser.parse_args()
    policy = json.loads(Path("configs/gcp_pilot.json").read_text())
    print(json.dumps(upload_verify(Storage(policy["bucket"], gcloud=args.gcloud), args.bundle,
                                   args.destination, policy), indent=2))
