from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from intent_mlops.domain import PredictionEvent
from intent_mlops.retraining.evidence import RetrainProtocolError, canonical_sha256


@dataclass(frozen=True)
class WindowObservation:
    window_id: str
    champion_version: str
    request_count: int
    oos_rate: float
    low_conf_rate: float

    def __post_init__(self) -> None:
        if not self.window_id or not self.champion_version:
            raise RetrainProtocolError("window and champion identifiers are required")
        if self.request_count <= 0:
            raise RetrainProtocolError("monitoring window must contain requests")
        for name in ("oos_rate", "low_conf_rate"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise RetrainProtocolError(f"{name} must be between zero and one")

    @classmethod
    def from_events(
        cls,
        window_id: str,
        events: list[PredictionEvent],
        *,
        low_confidence_threshold: float,
    ) -> WindowObservation:
        if not events:
            raise RetrainProtocolError("monitoring window must not be empty")
        versions = {event.prediction.model_version for event in events}
        if len(versions) != 1:
            raise RetrainProtocolError("a monitoring window cannot mix model versions")
        count = len(events)
        return cls(
            window_id=window_id,
            champion_version=versions.pop(),
            request_count=count,
            oos_rate=sum(event.is_ood for event in events) / count,
            low_conf_rate=sum(
                event.prediction.confidence < low_confidence_threshold for event in events
            )
            / count,
        )

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> WindowObservation:
        try:
            return cls(
                window_id=str(value["window_id"]),
                champion_version=str(value["champion_version"]),
                request_count=int(value["request_count"]),
                oos_rate=float(value["oos_rate"]),
                low_conf_rate=float(value["low_conf_rate"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RetrainProtocolError("invalid monitoring observation") from exc


@dataclass(frozen=True)
class MonitoringBaseline:
    baseline_version: str
    champion_version: str
    window_size: int
    stable_window_count: int
    alert_quantile: float
    oos_rate_threshold: float
    low_conf_rate_threshold: float
    source_window_ids: tuple[str, ...]
    source_sha256: str

    @property
    def baseline_sha256(self) -> str:
        return canonical_sha256(asdict(self))

    def to_envelope(self) -> dict[str, Any]:
        baseline = asdict(self)
        return {"baseline": baseline, "baseline_sha256": canonical_sha256(baseline)}

    @classmethod
    def from_envelope(cls, value: dict[str, Any]) -> MonitoringBaseline:
        baseline = value.get("baseline")
        if not isinstance(baseline, dict):
            raise RetrainProtocolError("monitoring baseline envelope is invalid")
        if value.get("baseline_sha256") != canonical_sha256(baseline):
            raise RetrainProtocolError("monitoring baseline hash is invalid")
        try:
            return cls(
                baseline_version=str(baseline["baseline_version"]),
                champion_version=str(baseline["champion_version"]),
                window_size=int(baseline["window_size"]),
                stable_window_count=int(baseline["stable_window_count"]),
                alert_quantile=float(baseline["alert_quantile"]),
                oos_rate_threshold=float(baseline["oos_rate_threshold"]),
                low_conf_rate_threshold=float(baseline["low_conf_rate_threshold"]),
                source_window_ids=tuple(baseline["source_window_ids"]),
                source_sha256=str(baseline["source_sha256"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RetrainProtocolError("monitoring baseline fields are invalid") from exc


@dataclass(frozen=True)
class MonitoringAssessment:
    window_id: str
    baseline_sha256: str
    oos_alert: bool
    low_conf_alert: bool
    anomalous: bool
    consecutive_alert_windows: int


def fit_stable_baseline(
    observations: list[WindowObservation],
    *,
    baseline_version: str,
    alert_quantile: float = 0.975,
    minimum_stable_windows: int = 100,
) -> MonitoringBaseline:
    if len(observations) < minimum_stable_windows:
        raise RetrainProtocolError(
            f"at least {minimum_stable_windows} stable windows are required; "
            f"received {len(observations)}"
        )
    if not 0.5 <= alert_quantile < 1.0:
        raise RetrainProtocolError("alert quantile must be in [0.5, 1.0)")
    versions = {observation.champion_version for observation in observations}
    sizes = {observation.request_count for observation in observations}
    ids = [observation.window_id for observation in observations]
    if len(versions) != 1:
        raise RetrainProtocolError("stable baseline cannot mix champion versions")
    if len(sizes) != 1:
        raise RetrainProtocolError("stable baseline cannot mix window sizes")
    if len(ids) != len(set(ids)):
        raise RetrainProtocolError("stable baseline contains duplicate window IDs")
    source = [asdict(item) for item in observations]
    return MonitoringBaseline(
        baseline_version=baseline_version,
        champion_version=versions.pop(),
        window_size=sizes.pop(),
        stable_window_count=len(observations),
        alert_quantile=alert_quantile,
        oos_rate_threshold=_quantile(
            sorted(item.oos_rate for item in observations), alert_quantile
        ),
        low_conf_rate_threshold=_quantile(
            sorted(item.low_conf_rate for item in observations), alert_quantile
        ),
        source_window_ids=tuple(ids),
        source_sha256=canonical_sha256(source),
    )


def assess_window(
    observation: WindowObservation,
    baseline: MonitoringBaseline,
    *,
    previous_consecutive_alerts: int = 0,
) -> MonitoringAssessment:
    if observation.champion_version != baseline.champion_version:
        raise RetrainProtocolError(
            "monitoring observation does not match the active champion baseline"
        )
    if observation.request_count != baseline.window_size:
        raise RetrainProtocolError("monitoring window size differs from frozen policy")
    oos_alert = observation.oos_rate > baseline.oos_rate_threshold
    low_conf_alert = observation.low_conf_rate > baseline.low_conf_rate_threshold
    anomalous = oos_alert or low_conf_alert
    consecutive = previous_consecutive_alerts + 1 if anomalous else 0
    return MonitoringAssessment(
        window_id=observation.window_id,
        baseline_sha256=baseline.baseline_sha256,
        oos_alert=oos_alert,
        low_conf_alert=low_conf_alert,
        anomalous=anomalous,
        consecutive_alert_windows=consecutive,
    )


class MonitoringBaselineStore:
    """Versioned baselines; champion changes invalidate only the active pointer."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def save_and_activate(self, baseline: MonitoringBaseline) -> None:
        state = self._read()
        state["baselines"][baseline.champion_version] = baseline.to_envelope()
        state["active_champion_version"] = baseline.champion_version
        state["pending_champion_version"] = None
        self._write(state)

    def active(self) -> MonitoringBaseline | None:
        state = self._read()
        version = state["active_champion_version"]
        if version is None:
            return None
        return MonitoringBaseline.from_envelope(state["baselines"][version])

    def require_new_baseline(self, champion_version: str) -> None:
        state = self._read()
        state["active_champion_version"] = None
        state["pending_champion_version"] = champion_version
        self._write(state)

    def state(self) -> dict[str, Any]:
        return self._read()

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {
                "store_version": "1.0",
                "active_champion_version": None,
                "pending_champion_version": None,
                "baselines": {},
            }
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RetrainProtocolError("monitoring baseline store is invalid") from exc
        if not isinstance(value, dict) or not isinstance(value.get("baselines"), dict):
            raise RetrainProtocolError("monitoring baseline store is invalid")
        return value

    def _write(self, value: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)


def _quantile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise RetrainProtocolError("cannot calculate a quantile without observations")
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight
