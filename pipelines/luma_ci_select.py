"""Fetch only the exact successful CI artifact selected by the operator."""
import argparse
import json
import re
import subprocess
from pathlib import Path

from intent_mlops.deployment.cloud_guard import verify_ci_run
from pipelines.luma_cloud_release import check_artifact, digest


def api(path):
    return json.loads(subprocess.run(["gh", "api", path], check=True, capture_output=True,
                                     text=True).stdout)


def select(run_id, commit, output, policy):
    if not re.fullmatch(r"[0-9]+", run_id) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Numeric run ID and full commit SHA required")
    repository = policy["repository"]
    run = api(f"repos/{repository}/actions/runs/{run_id}")
    jobs = api(f"repos/{repository}/actions/runs/{run_id}/jobs?per_page=100")["jobs"]
    verify_ci_run(run, jobs, repository=repository, commit=commit)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    subprocess.run(["gh", "run", "download", run_id, "--repo", repository, "--name",
                    "application-image-and-evidence", "--dir", str(output)], check=True)
    proof, _, _ = check_artifact(output)
    selection = {"repository": repository, "ci_run_id": run_id, "commit": commit,
                 "ci_url": run["html_url"], "ci_image": proof["image_id"],
                 "archive_sha256": digest(output / "image.tar.gz")}
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(select(args.run, args.commit, args.output,
                           json.loads(Path("configs/gcp_pilot.json").read_text())), indent=2))
