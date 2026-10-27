"""Bind smoke/OpenAPI evidence to the image identifier returned by the builder."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    args = parser.parse_args()
    directory = args.reports
    smoke = json.loads((directory / "assistant-smoke.json").read_text())
    if smoke["status"] != "passed":
        raise ValueError("Assistant smoke failed")
    schema = directory / "assistant-openapi.json"
    proof = {"status": "passed", "image_id": (directory / "image-id.txt").read_text().strip(),
             "openapi_sha256": hashlib.sha256(schema.read_bytes()).hexdigest(),
             "mode": "mock", "checks": smoke["checks"]}
    (directory / "image-evidence.json").write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    main()
