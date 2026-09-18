"""Check the locked continuation locally; never calls GPU or starts replay."""
import json

from intent_mlops.config import PROJECT_ROOT
from intent_mlops.inference.batch import sha256_file
from intent_mlops.simulation.batch_replay import write_json
from intent_mlops.simulation.continuation import preflight


def main():
    report = preflight(PROJECT_ROOT)
    report["implementation_sha256"] = {
        name: sha256_file(PROJECT_ROOT / name) for name in (
            "src/intent_mlops/simulation/continuation.py",
            "src/intent_mlops/simulation/batch_replay.py",
            "src/intent_mlops/simulation/live_stream.py",
            "src/intent_mlops/retraining/accumulator.py",
        )
    }
    path = PROJECT_ROOT / "runtime/protocols/stage2-runner-preflight/report.json"
    write_json(path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
