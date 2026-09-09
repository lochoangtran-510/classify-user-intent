from __future__ import annotations

import json
import os
from pathlib import Path

from intent_mlops.retraining.evidence import RetrainProtocolError
from intent_mlops.retraining.policy import RetrainDecision


class RetrainDecisionStore:
    """Immutable and idempotent filesystem store for policy decisions."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def save(self, decision: RetrainDecision) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{decision.decision_id}.json"
        value = decision.to_dict()
        if path.exists():
            existing = self.load(path)
            if existing.to_dict() != value:
                raise RetrainProtocolError("refusing to overwrite an immutable retrain decision")
            return path
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
        return path

    @staticmethod
    def load(path: str | Path) -> RetrainDecision:
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RetrainProtocolError("invalid retrain decision artifact") from exc
        if not isinstance(value, dict):
            raise RetrainProtocolError("retrain decision must be a JSON object")
        return RetrainDecision.from_dict(value)
