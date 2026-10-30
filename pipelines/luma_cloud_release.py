"""VM-side selected-image deployment. Never build an image or roll user data backward.

Run with the VM operator's privileges, after the GitHub-side CI provenance check.
Input archives are private CI artifacts, not customer uploads. Full errors stay private.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import tarfile
from datetime import UTC, datetime
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    temporary = path.with_suffix(".partial")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def command(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=240).stdout


def check_artifact(directory):
    directory = Path(directory)
    proof = json.loads((directory / "image-evidence.json").read_text())
    scan = json.loads((directory / "image-scan.json").read_text())
    if (proof.get("status") != "passed" or not scan.get("Results")
            or scan.get("Metadata", {}).get("ImageID") != proof.get("image_id")):
        raise ValueError("Image smoke/scan identity mismatch or incomplete scan")
    if any(v.get("Severity") in {"HIGH", "CRITICAL"}
           for result in scan["Results"] for v in result.get("Vulnerabilities", [])):
        raise ValueError("High/critical vulnerabilities block deployment")
    with tarfile.open(directory / "image.tar.gz", "r:gz") as archive:
        manifest = json.load(archive.extractfile("manifest.json"))
        if len(manifest) != 1:
            raise ValueError("Exactly one tested image is required")
        member = archive.getmember(manifest[0]["Config"])
        if not member.isfile() or member.size > 4 * 1024 * 1024:
            raise ValueError("Invalid image config")
        data = archive.extractfile(member).read()
        if "sha256:" + hashlib.sha256(data).hexdigest() != proof["image_id"]:
            raise ValueError("Archive config differs from scanned image")
    return proof, json.loads(data), manifest[0].get("RepoTags", [])


def equivalent_image(imported, archived):
    # Docker may normalize metadata on import. Check every runtime configuration
    # field and the ordered root filesystem rather than silently trusting a tag.
    return (imported["RootFS"]["Type"] == archived["rootfs"]["type"]
            and imported["RootFS"]["Layers"] == archived["rootfs"]["diff_ids"]
            and imported["Config"] == archived["config"]
            and imported["Os"] == archived["os"]
            and imported["Architecture"] == archived["architecture"])


def probe_release(compose, frozen, manifest_path):
    raw = command(*compose, "exec", "-T", "assistant", "python", "-c",
                  "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/ready',timeout=5).read().decode())")
    ready = json.loads(raw)
    if not ready.get("manual") or ready.get("inference", {}).get("status") != "ready":
        raise ValueError("Release readiness failed")
    # Production /ready intentionally omits model identity. Read the configured
    # manifest inside the running container over the existing operator channel.
    mounted = command(*compose, "exec", "-T", "assistant", "python", "-c",
                      "import hashlib,os; from intent_mlops.config import load_settings; "
                      "s=load_settings(os.environ['INTENT_MLOPS_CONFIG']); "
                      "print(hashlib.sha256(s.model.serving_manifest.read_bytes()).hexdigest())").strip()
    if mounted != frozen[str(manifest_path)]:
        raise ValueError("Runtime model identity mismatch")
    if any(digest(Path(p)) != h for p, h in frozen.items()):
        raise ValueError("Frozen config/model changed")
    return {**ready, "operator_verified_manifest_sha256": mounted}


def deploy(directory, root, *, inject_failure=False):
    directory, root = Path(directory).resolve(), Path(root).resolve()
    if not root.is_dir() or not (root / "compose.json").is_file():
        raise ValueError("Existing VM deployment required")
    os.umask(0o077)
    ledger = root / "application-releases"
    ledger.mkdir(mode=0o700, exist_ok=True)
    with (ledger / "deploy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proof, archived, tags = check_artifact(directory)
        selection = json.loads((directory / "selection.json").read_text())
        if not re.fullmatch(r"[0-9a-f]{40}", selection["commit"]):
            raise ValueError("Release commit required")
        compose_path = root / "compose.json"
        original = json.loads(compose_path.read_text())
        previous = original["services"]["assistant"]["image"]
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", previous):
            raise ValueError("Previous image must be locally pinned")
        model_files = [root / "config/application.yaml", root / "config/assistant_modal_manifest.json"]
        frozen = {str(p): digest(p) for p in model_files}
        run = ledger / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        run.mkdir(mode=0o700)
        write(run / "previous-compose.json", original)
        report = {"status": "preparing", "started_at": datetime.now(UTC).isoformat(),
                  "selection": selection, "ci_image": proof["image_id"], "previous_image": previous,
                  "archive_sha256": digest(directory / "image.tar.gz"), "frozen": frozen}
        write(run / "report.json", report)
        command("docker", "load", "-i", str(directory / "image.tar.gz"))
        candidates = [proof["image_id"], *tags]
        imported = None
        for candidate in candidates:
            try:
                value = json.loads(command("docker", "image", "inspect", candidate))[0]
            except subprocess.CalledProcessError:
                continue
            if equivalent_image(value, archived):
                imported = value
                break
        if imported is None:
            raise ValueError("Loaded image differs from tested rootfs or runtime configuration")
        image = imported["Id"]
        report["imported_image"] = image
        # Snapshot and verification execute with no network, using the existing image.
        backup_code = (
            "import json; from intent_mlops.assistant.operations import backup_database; "
            "m=backup_database('/source/app.db','/backup/app.db',"
            + repr({"commit": selection["commit"], "previous_image": previous}) + "); "
            "print(json.dumps({'sha256':m['sha256'],'tables':len(m['inventory']['tables'])}))"
        )
        # Dropping all capabilities means UID 0 cannot bypass the private source
        # directory permissions. Read as its real owner, still on a read-only mount.
        owner = (root / 'app/app.db').stat()
        os.chown(run, owner.st_uid, owner.st_gid)
        report["backup"] = json.loads(command(
            "docker", "run", "--rm", "--network", "none", "--read-only", "--cap-drop", "ALL",
            "-v", f"{root / 'app'}:/source:ro", "-v", f"{run}:/backup",
            "--user", f"{owner.st_uid}:{owner.st_gid}", "--entrypoint", "python", previous, "-c", backup_code))
        updated = json.loads(json.dumps(original))
        for name in ("assistant", "staff"):
            updated["services"][name]["image"] = image
            updated["services"][name]["pull_policy"] = "never"
        compose = ["docker", "compose", "-f", str(compose_path)]

        def probe():
            return probe_release(compose, frozen, model_files[1])

        try:
            report["status"] = "deploying"
            write(run / "report.json", report)
            write(compose_path, updated)
            command(*compose, "up", "-d", "--no-build", "--wait", "--wait-timeout", "120", "assistant", "staff")
            report["readiness"] = probe()
            if inject_failure:
                raise RuntimeError("Operator-requested release rollback rehearsal")
            report["status"] = "active"
        except Exception:  # Restore configuration/code only; never copy the backup over live data.
            write(compose_path, original)
            command(*compose, "up", "-d", "--no-build", "--wait", "--wait-timeout", "120", "assistant", "staff")
            report["rollback_readiness"] = probe()
            report["status"] = "rolled_back"
            write(run / "report.json", report)
            if not inject_failure:
                raise
        finally:
            report["finished_at"] = datetime.now(UTC).isoformat()
            write(run / "report.json", report)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("/srv/luma"))
    parser.add_argument("--rollback-drill", action="store_true")
    args = parser.parse_args()
    print(json.dumps(deploy(args.artifact, args.root, inject_failure=args.rollback_drill), indent=2))
