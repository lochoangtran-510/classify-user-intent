from __future__ import annotations

import json
import os
from collections.abc import Collection
from pathlib import Path
from typing import Any

from intent_mlops.retraining.evidence import (
    RetrainProtocolError,
    ReviewRecord,
    ReviewResult,
    canonical_sha256,
)


class NewIntentAccumulatorStore:
    """Persistent, idempotent new-intent evidence with promotion rollovers."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def add(
        self,
        record: ReviewRecord,
        *,
        reviewed_at: str,
        window_sequence: int | None = None,
        verified_previous_champion: str | None = None,
    ) -> bool:
        if record.result != ReviewResult.NEW_INTENT:
            raise RetrainProtocolError(
                "only confirmed NEW_INTENT reviews enter the novelty accumulator"
            )
        if not reviewed_at.strip():
            raise RetrainProtocolError("reviewed_at must not be empty")
        if window_sequence is not None and window_sequence < 0:
            raise RetrainProtocolError("window_sequence must be non-negative")
        state = self._read()
        active = state["active"]
        if active["champion_version"] is None:
            active["champion_version"] = record.source_model_version
        for label, intent in active["intents"].items():
            samples = intent["samples"]
            if record.sample_id not in samples:
                continue
            if (
                label != record.resolved_label
                or samples[record.sample_id]["review"] != record.to_dict()
            ):
                raise RetrainProtocolError(
                    "sample ID was already accumulated with different ground truth"
                )
            return False
        if (active["champion_version"] != record.source_model_version
                and not (record.source_model_version == verified_previous_champion
                         and any(h["champion_version"] == verified_previous_champion
                                 and h["closed_by_champion_version"] == active["champion_version"]
                                 for h in state["history"]))):
            raise RetrainProtocolError("new-intent evidence does not belong to the active champion")
        label = str(record.resolved_label)
        intent = active["intents"].setdefault(
            label,
            {
                "first_seen": reviewed_at,
                "last_seen": reviewed_at,
                "first_seen_window": window_sequence,
                "last_seen_window": window_sequence,
                "samples": {},
            },
        )
        intent["last_seen"] = reviewed_at
        if intent.get("first_seen_window") is None and window_sequence is not None:
            intent["first_seen_window"] = window_sequence
        if window_sequence is not None:
            intent["last_seen_window"] = window_sequence
        intent["samples"][record.sample_id] = {
            "reviewed_at": reviewed_at,
            "review": record.to_dict(),
        }
        self._write(state)
        return True

    def records(self) -> tuple[ReviewRecord, ...]:
        active = self._read()["active"]
        return tuple(
            ReviewRecord.from_dict(sample["review"])
            for intent in active["intents"].values()
            for sample in intent["samples"].values()
        )

    def counts(self) -> dict[str, int]:
        active = self._read()["active"]
        return {
            label: len(intent["samples"]) for label, intent in sorted(active["intents"].items())
        }

    def age_windows(self, *, current_window_sequence: int) -> dict[str, int]:
        """Return controller-safe ages without exposing benchmark stage boundaries."""
        if current_window_sequence < 0:
            raise RetrainProtocolError("current_window_sequence must be non-negative")
        active = self._read()["active"]
        ages: dict[str, int] = {}
        for label, intent in sorted(active["intents"].items()):
            first = intent.get("first_seen_window")
            if first is None:
                raise RetrainProtocolError(
                    f"intent {label} has no first_seen_window; rebuild the evidence snapshot"
                )
            if int(first) > current_window_sequence:
                raise RetrainProtocolError(
                    f"intent {label} was first seen after the current window"
                )
            ages[label] = current_window_sequence - int(first)
        return ages

    def rollover_after_promotion(
        self, *, new_champion_version: str, promoted_at: str,
        supported_intents: Collection[str],
    ) -> None:
        if not new_champion_version.strip() or not promoted_at.strip():
            raise RetrainProtocolError("promotion version and timestamp are required")
        if isinstance(supported_intents, str) or not supported_intents:
            raise RetrainProtocolError("explicit nonempty champion intent set is required")
        supported = set(supported_intents)
        if any(not isinstance(label, str) or not label.strip() for label in supported):
            raise RetrainProtocolError("champion intents must be nonempty strings")
        state = self._read()
        active = state["active"]
        if active["champion_version"] == new_champion_version:
            return  # A repeated deployment callback must not archive evidence twice.
        if active["champion_version"] is not None or active["intents"]:
            state["history"].append(
                {
                    **active,
                    "closed_by_champion_version": new_champion_version,
                    "closed_at": promoted_at,
                }
            )
        state["active"] = {
            "champion_version": new_champion_version,
            # Keep original source_model_version and timestamps for provenance.
            "intents": {label: intent for label, intent in active["intents"].items()
                        if label not in supported},
        }
        self._write(state)

    def snapshot(self) -> dict[str, Any]:
        return self._read()

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {
                "store_version": "1.0",
                "active": {"champion_version": None, "intents": {}},
                "history": [],
            }
        try:
            envelope = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RetrainProtocolError("new-intent accumulator is invalid") from exc
        state = envelope.get("state") if isinstance(envelope, dict) else None
        if not isinstance(state, dict) or envelope.get("state_sha256") != canonical_sha256(state):
            raise RetrainProtocolError("new-intent accumulator hash is invalid")
        return state

    def _write(self, state: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        envelope = {"state": state, "state_sha256": canonical_sha256(state)}
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(envelope, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)
