"""Submit and collect the private Qwen3-4B Kaggle smoke test through Kaggle CLI."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = PROJECT_ROOT / "kaggle" / "qwen3_4b_smoke"


def _run(command: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)


def _write_log(path: Path, result: subprocess.CompletedProcess[str]) -> None:
    path.write_text(
        "COMMAND\n"
        + " ".join(result.args)
        + "\n\nSTDOUT\n"
        + result.stdout
        + "\nSTDERR\n"
        + result.stderr,
        encoding="utf-8",
    )


def _ensure_success(result: subprocess.CompletedProcess[str], action: str) -> None:
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"Kaggle {action} failed: {detail or 'unknown error'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run private Qwen3-4B base-model smoke test through Kaggle API/CLI."
    )
    parser.add_argument("--owner", required=True, help="Your Kaggle username (profile slug).")
    parser.add_argument("--slug", default="qwen3-4b-smoke", help="Private Kaggle kernel slug.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runtime" / "kaggle" / "qwen3-4b-smoke",
        help="Where Kaggle logs and result files are downloaded.",
    )
    parser.add_argument("--wait", action="store_true", help="Wait for the run and download output.")
    parser.add_argument(
        "--poll-seconds", type=int, default=20, help="Status polling interval when --wait is set."
    )
    parser.add_argument(
        "--max-wait-seconds", type=int, default=1800, help="Maximum wait time when --wait is set."
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if shutil.which("kaggle") is None:
        print(
            "Kaggle CLI is not installed. Install it with: .venv/bin/pip install kaggle",
            file=sys.stderr,
        )
        return 2

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    kernel_ref = f"{args.owner}/{args.slug}"

    with tempfile.TemporaryDirectory(prefix="qwen3-kaggle-") as temporary:
        job_dir = Path(temporary)
        shutil.copy2(TEMPLATE_DIR / "qwen3_smoke.py", job_dir / "qwen3_smoke.py")
        metadata = json.loads((TEMPLATE_DIR / "kernel-metadata.template.json").read_text())
        metadata["id"] = kernel_ref
        metadata["title"] = args.slug.replace("-", " ").title()
        (job_dir / "kernel-metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )

        pushed = _run(
            [
                "kaggle",
                "kernels",
                "push",
                "-p",
                str(job_dir),
                "--accelerator",
                "NvidiaTeslaT4",
            ]
        )
        _write_log(output_dir / "push.log", pushed)
        _ensure_success(pushed, "kernel push")

    print(f"Submitted private Kaggle run: {kernel_ref}")
    if not args.wait:
        print(f"Check it with: kaggle kernels status {kernel_ref}")
        return 0

    deadline = time.monotonic() + args.max_wait_seconds
    while time.monotonic() < deadline:
        status = _run(["kaggle", "kernels", "status", kernel_ref])
        _write_log(output_dir / "status.log", status)
        _ensure_success(status, "kernel status")
        state = (status.stdout + status.stderr).strip().lower()
        print(state)
        if "complete" in state:
            downloaded = _run(
                ["kaggle", "kernels", "output", kernel_ref, "-p", str(output_dir), "--force"]
            )
            _write_log(output_dir / "download.log", downloaded)
            _ensure_success(downloaded, "kernel output download")
            print(f"Downloaded results to: {output_dir}")
            return 0
        if "error" in state or "failed" in state or "cancel" in state:
            raise RuntimeError(f"Kaggle run ended unsuccessfully: {state}")
        time.sleep(args.poll_seconds)

    raise TimeoutError(f"Kaggle run did not finish within {args.max_wait_seconds} seconds")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, TimeoutError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
