"""Paced isolated replay, including verified continuation from the rejected candidate."""
from __future__ import annotations

import json
import logging
import math
import threading
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from uuid import uuid4

import yaml

from intent_mlops.config import PROJECT_ROOT
from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.inference.batch import read_jsonl
from intent_mlops.simulation.batch_replay import replay_batch, write_json
from intent_mlops.training.snapshot import SnapshotConfig, build_continual_training_snapshot

ACTIVE = {"RUNNING", "STOPPING", "FINALIZING"}


class LiveStreamController:
    def __init__(self, runtime: Path, gateway, registry_factory=None, continuation_lock: Path | None = None):
        self.runtime = runtime
        self.gateway = gateway
        self.registry_factory = registry_factory
        self.continuation_lock = continuation_lock or PROJECT_ROOT / "configs/continual_stage2_lock.json"
        self.after_promotion = bool(gateway and gateway.manifest["model_version"] != "qwen3-v0-90")
        self.output = None
        self.repository = None
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None
        self.info = {"status": "IDLE", "events_processed": 0}
        pointer = runtime / "current-stream.json"
        if pointer.is_file():
            self.info = json.loads(pointer.read_text())
            self.output = runtime / "sessions" / self.info["session_id"]
            if (self.output / "app.db").is_file():
                self.repository = SQLiteRepository(self.output / "app.db")
            if self.info["status"] in ACTIVE:
                self.info["status"] = "INTERRUPTED"
                self.info["error"] = "API restarted; create a new session. Existing evidence is preserved."
                self._save()

    def _checkpoint_path(self):
        path = self.runtime / "continuation-checkpoint.json"
        return path if path.is_file() else None

    def _preflight(self, root):
        from intent_mlops.simulation.continuation import preflight
        checkpoint = self._checkpoint_path()
        if checkpoint is None:
            return preflight(root, self.gateway, self.continuation_lock)
        return preflight(root, self.gateway, self.continuation_lock, checkpoint)

    def state(self):
        with self.lock:
            return {**self.info, "continuation_only": self.after_promotion}

    def _save(self):
        write_json(self.runtime / "current-stream.json", self.info)

    def start(self, mode: str, rate: float, limit: int, review_strategy: str = "ood",
              continuation: bool = False):
        if review_strategy not in {"ood", "cluster20"}:
            raise ValueError("Choose ood or cluster20 review")
        if mode not in {"batch", "live"} or not math.isfinite(rate) or not .1 <= rate <= 100:
            raise ValueError("Choose batch/live and a rate between 0.1 and 100 requests/s")
        if not 1 <= limit <= (4000 if continuation else 2000):
            raise ValueError("Stage-1 limit must be between 1 and 2000")
        if mode == "live" and self.gateway is None:
            raise ValueError("Live GPU backend is unavailable")
        if self.after_promotion and not continuation:
            raise ValueError("The promoted champion requires locked continuation; V0 batch/fresh replay is disabled")
        if continuation:
            if mode != "live" or review_strategy != "cluster20":
                raise ValueError("Locked continuation requires live GPU and cluster20")
            report = self._preflight(PROJECT_ROOT)
            if self.after_promotion:
                from intent_mlops.simulation.continuation import ReadOnlyRepository

                # Never silently replay an already consumed prefix after Stop/Close.
                for path in self.runtime.glob("sessions/*/app.db"):
                    previous = ReadOnlyRepository(path).list_prediction_events(report["next_sequence"])
                    if len(previous) >= report["next_sequence"]:
                        raise ValueError("Continuation already consumed requests; prepare a checkpoint from that session before resuming")
        with self.lock:
            if self.info["status"] in ACTIVE or (self.thread and self.thread.is_alive()):
                raise ValueError("A stream is already running")
            session = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
            self.output = self.runtime / "sessions" / session
            self.repository = None
            self.info = {"session_id": session, "status": "RUNNING", "mode": mode,
                         "rate": rate, "limit": limit, "events_processed": 0,
                         "review_strategy": review_strategy, "continuation": continuation,
                         "review_samples_resolved": 0, "started_at": datetime.now(UTC).isoformat()}
            self.stop_event.clear()
            self._save()
            self.thread = threading.Thread(target=self._run, daemon=True, name="intent-stream")
            self.thread.start()
            return self.state()

    def stop(self):
        with self.lock:
            if self.info["status"] == "RUNNING":
                self.info["status"] = "STOPPING"
                self.stop_event.set()
                self._save()
            return self.state()

    def set_rate(self, rate):
        if not math.isfinite(rate) or not .1 <= rate <= 100:
            raise ValueError("Rate must be between 0.1 and 100 requests/s")
        with self.lock:
            self.info["rate"] = rate
            self._save()
        return self.state()

    def close(self):
        with self.lock:
            if self.info["status"] in ACTIVE or (self.thread and self.thread.is_alive()):
                raise ValueError("Stop the current session first")
            self.info = {"status": "IDLE", "events_processed": 0}
            self.repository = None
            self.output = None
            (self.runtime / "current-stream.json").unlink(missing_ok=True)
            return self.state()

    def _run(self):
        started = monotonic()
        last_start = None
        output = self.output
        def before_event():
            nonlocal last_start
            # Serial backpressure: never accumulate an unbounded GPU queue.
            if last_start is not None and self.stop_event.wait(
                    max(0, last_start + 1 / self.state()["rate"] - monotonic())):
                return False
            last_start = monotonic()
            return not self.stop_event.is_set()

        def progress(values):
            with self.lock:
                if self.repository is None:
                    self.repository = SQLiteRepository(output / "app.db")
                self.info.update(values)
                self.info["elapsed_seconds"] = monotonic() - started
                self._save()

        try:
            root = PROJECT_ROOT
            data = root / "data/processed/clinc_cgid_90_20_20_20_v1"
            bundle = root / "runtime/kaggle/qwen3-stream/qwen3_stream_bundle"
            settings = yaml.safe_load((root / "configs/stream_development.yaml").read_text())
            draft = yaml.safe_load((root / "configs/retrain_policy_stage1.yaml").read_text())
            training = yaml.safe_load((root / "configs/training_policy_stage1.yaml").read_text())
            continuation = None
            continuation_source = None
            if self.state().get("continuation"):
                from intent_mlops.simulation.continuation import load_lock

                report = self._preflight(root)
                continuation = load_lock(self.continuation_lock, root)
                protocol = continuation["protocol"]
                continuation_source = root / protocol["continuation"]["source_session"]
                draft = protocol["retrain"]
                settings = {"selected": draft["selected"], "seed": protocol["review"]["seed"],
                            "development_baseline": protocol["monitoring_baseline"],
                            "replay_per_old_intent": protocol["training"]["data"]["replay_per_old_intent"]}
                training = protocol["training"]
            encoder = None
            if self.state()["review_strategy"] == "cluster20":
                from intent_mlops.retraining.online_embeddings import OnlineReviewEncoder

                settings["selected"]["review_budget_per_window"] = 50
                encoder = OnlineReviewEncoder(root / "runtime/review-embeddings")
                if continuation is not None:
                    expected = continuation["protocol"]["review"]["encoder"]
                    for key in ("model", "model_files_sha256", "packages"):
                        if encoder.metadata[key] != expected[key]:
                            raise ValueError(f"Locked review encoder mismatch: {key}")
            summary = replay_batch(
                bundle=bundle, stream=data / "stream.jsonl", oracle=data / "oracle.jsonl",
                output=output, draft=draft, settings=settings, training_policy=training,
                live_gateway=self.gateway if self.state()["mode"] == "live" else None,
                limit=self.state()["limit"], wall_clock=True,
                before_event=before_event, on_progress=progress, window_encoder=encoder,
                continuation=continuation, continuation_source=continuation_source,
                checkpoint_path=self._checkpoint_path() if continuation else None)
            if continuation is not None:
                write_json(output / "preflight.json", report)
            if encoder is not None:
                write_json(output / "review_encoder.json", encoder.metadata)
            with self.lock:
                self.info["status"] = "FINALIZING"
                self._save()
            if summary["first_retrain_request"]:
                decision = summary["first_retrain_request"]["decision"]
                transition = continuation["protocol"].get("champion_transition") if continuation else None
                schema = json.loads((root / (transition["schema"] if transition else
                                             "runtime/modal/v0/label_schema.json")).read_text())
                selected = settings["selected"]
                build_continual_training_snapshot(
                    output_dir=output / "snapshot", champion_schema=schema, repository=self.repository,
                    parent_model=(transition["parent_model"] if transition else
                                  {"model_version": decision["champion_version"]}),
                    confirmed_new_rows=read_jsonl(output / "confirmed-new.jsonl"),
                    old_training_rows=read_jsonl(root / transition["replay_pool"] if transition else
                                                data / "initial_train_stage0.jsonl"),
                    validation_pool=read_jsonl(data / "validation_pool.jsonl"), training_policy=training,
                    config=SnapshotConfig(
                        candidate_version=f"candidate-{output.name}",
                        data_version=decision["output"]["dataset_version_to_build"],
                        schema_version=f"schema-{output.name}",
                        min_train_samples_per_new_intent=selected["min_train_samples_per_new_intent"],
                        min_total_new_train_samples=selected["min_total_new_train_samples"],
                        replay_per_old_intent=settings["replay_per_old_intent"],
                        replay_oos_samples=training["data"]["replay_oos_samples"],
                        min_validation_samples_per_new_intent=draft["data_gate"]["min_validation_samples_per_new_intent"],
                        seed=settings["seed"],
                    ))
                summary["snapshot"] = str(output / "snapshot")
                now = datetime.now(UTC).isoformat()
                self.repository.create_retrain_job({
                    "job_id": output.name, "trigger_reason": "STREAM_POLICY_REQUEST",
                    "dataset_version": decision["output"]["dataset_version_to_build"],
                    "schema_version": f"schema-{output.name}", "model_parent": decision["champion_version"],
                    "strategy": "continual_qlora", "status": "SNAPSHOT_READY",
                    "created_at": now, "updated_at": now,
                })
            summary["elapsed_seconds"] = monotonic() - started
            summary["throughput_rps"] = summary.get("session_events_processed", summary["events_processed"]) / summary["elapsed_seconds"]
            events = self.repository.list_prediction_events(4000) if self.repository else []
            if continuation is not None:
                previous = report["preserved_requests"]
                new_ids = {r["event_id"] for r in read_jsonl(data / "stream.jsonl")[previous:summary["events_processed"]]}
                events = [e for e in events if e.event_id in new_ids]
            warm = sorted(e.prediction.latency_ms for e in events
                          if e.prediction.cold_start is False and e.prediction.latency_ms is not None)
            cold = [e.prediction.latency_ms for e in events if e.prediction.cold_start is True]
            summary.update(warm_request_count=len(warm), cold_start_count=len(cold),
                           warm_p50_ms=warm[math.ceil(len(warm) * .5) - 1] if warm else None,
                           warm_p95_ms=warm[math.ceil(len(warm) * .95) - 1] if warm else None,
                           cold_start_latency_ms=cold)
            write_json(output / "summary.json", summary)
            if self.registry_factory:
                try:
                    registry = self.registry_factory()
                    run_id = registry.log_stream_replay(output)
                    summary["mlflow_run_id"] = run_id
                except Exception:
                    logging.getLogger(__name__).exception("Stream MLflow logging failed")
                    summary["mlflow_error"] = "Evidence saved locally; MLflow logging failed."
            write_json(output / "summary.json", summary)
            (output / "report.md").write_text(
                f"# Stream demo {output.name}\n\n"
                f"- Prediction source: {summary['prediction_source']}\n"
                f"- Events: {summary['events_processed']}\n"
                f"- Resolved reviews: {summary['review_samples_resolved']}\n"
                f"- Throughput: {summary['throughput_rps']:.3f} request/s\n"
                f"- Warm p50 / p95 (API to GPU and back): {summary['warm_p50_ms']} / {summary['warm_p95_ms']} ms\n"
                f"- First-container request latencies: {cold} ms\n"
                f"- Retrain requested: {bool(summary['first_retrain_request'])}\n"
                f"- Snapshot: {summary.get('snapshot', 'not requested')}\n\n"
                "Development CLINC replay; not real-user traffic or a load benchmark. "
                "No training was submitted and no model was promoted.\n")
            progress(summary)
            with self.lock:
                self.info["status"] = ("FAILED" if summary.get("inference_error") else
                                       "STOPPED" if self.stop_event.is_set() else "COMPLETED")
                self._save()
        except Exception:
            logging.getLogger(__name__).exception("Stream session failed")
            with self.lock:
                self.info["status"] = "FAILED"
                self.info["error"] = "Stream stopped on error; existing evidence is preserved. Check API logs."
                self._save()
