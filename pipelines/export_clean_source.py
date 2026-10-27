"""Export reviewable sources to test without personal runtime, weights, venv or secrets."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOTS = {".github", ".streamlit", "apps", "configs", "data", "deploy", "docs", "kaggle", "pipelines", "requirements", "spec", "src", "tests"}


def export(root, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.exists():
        raise ValueError("Export destination must be new")
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root, capture_output=True, check=True).stdout.decode().split("\0")
    inventory = []
    for name in sorted(set(files) - {""}):
        relative = Path(name)
        source = root / relative
        if (not source.is_file() or source.is_symlink() or "__pycache__" in relative.parts
                or (len(relative.parts) > 1 and relative.parts[0] not in ROOTS)):
            continue
        if len(relative.parts) == 1 and not (name.startswith("Dockerfile") or relative.suffix in {".yaml", ".toml"} or name in {"README.md", ".gitignore", ".dockerignore", ".env.example"}):
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        inventory.append({"path": name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    (destination / "source-inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    return len(inventory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({"files": export(Path.cwd(), args.destination)}))
