"""Read-only, chronological audit of reviewed corrections and unserved intents.

Reconstructs missing snapshot rows from released reviews and verifies their original
hashes. No inference, fitting of the serving model, policy change or label release.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer

from intent_mlops.data.confirmed import materialize_confirmed_training_rows
from intent_mlops.inference.batch import read_jsonl, sha256_file
from intent_mlops.retraining.evidence import ReviewRecord
from intent_mlops.retraining.policy import RetrainDecision
from intent_mlops.simulation.continuation import load_lock
from intent_mlops.simulation.cycle_checkpoint import inspect_checkpoint
from intent_mlops.training.snapshot import _normalize_rows, _sample_replay

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("runtime/modal/full-stream-20260928")
DATA = Path("data/processed/clinc_cgid_90_20_20_20_v1")


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def jsonl_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()


def row_id(row: dict) -> str:
    return next(
        str(row[k]) for k in ("sample_id", "source_sample_id", "event_id", "id") if row.get(k)
    )


def classify_backlog(count: int, trained: bool, ready_at: int | None, last_trigger: int) -> str:
    if count < 5:
        return "fewer_than_five_confirmed"
    if trained:
        return "trained_but_candidate_rejected_g4"
    if ready_at is not None and ready_at > last_trigger:
        return "became_ready_after_last_training_trigger"
    return "ready_but_untrained_requires_investigation"


def evidence_for_intent(records: list[dict], label: str) -> dict:
    relevant = [r for r in records if r["true_label"] == label]
    wrong = Counter(r["candidate_label"] for r in relevant if r["candidate_label"] != label)
    correct = sum(r["candidate_label"] == label for r in relevant)
    return {
        "n": len(relevant),
        "correct_after_rejection": correct,
        "recall_after_rejection": correct / len(relevant) if relevant else None,
        "wrong_labels_after_rejection": dict(sorted(wrong.items())),
        "raw_classification_before_rejection": "not_available_in_this_evidence_file",
    }


class Sources:
    def __init__(self, root: Path):
        self.root = root
        self.hashes: dict[str, str] = {}

    def track(self, relative: Path | str) -> Path:
        p = self.root / relative
        self.hashes[str(p.relative_to(self.root))] = sha256_file(p)
        return p

    def read(self, relative: Path | str) -> Any:
        return json.loads(self.track(relative).read_text())

    def rows(self, relative: Path | str) -> list[dict]:
        return read_jsonl(self.track(relative))


def reconstruct_cycles(
    root: Path, source: Sources, reviews: list[dict], public: list[dict], protocol: dict
) -> tuple[list[dict], list[dict]]:
    summary = source.read(BASE / "verified-summary.json")
    entries = [
        (
            1800,
            Path("runtime/promotion/cluster20-development"),
            Path("runtime/modal/live/sessions/20260913T091311-75b24ac1"),
        ),
        (
            2542,
            Path("runtime/promotion/stage2-backlog-development"),
            Path("runtime/modal/live/sessions/20260918T011955-1e8985b1"),
        ),
    ]
    for cycle in summary["cycles_since_3046"]:
        directory = BASE / Path(cycle["decision_file"]).parent
        plan = source.read(directory / "evaluation_plan.json")
        candidate = plan["snapshot_manifest"]["candidate_version"]
        session = (
            Path("runtime/modal/champion5/sessions/20260921T015948-09bc12e4")
            if cycle["sequence"] == 3046
            else BASE / "remote/sessions" / candidate.removeprefix("candidate-")
        )
        entries.append((cycle["sequence"], directory, session))
    pool = source.rows(DATA / "initial_train_stage0.jsonl")
    cycles = []
    for sequence, directory, session in entries:
        plan = source.read(directory / "evaluation_plan.json")
        decision = source.read(directory / "decision.json")
        manifest = plan["snapshot_manifest"]
        trigger = source.read(session / "summary.json")["first_retrain_request"]
        if trigger["at_sequence"] != sequence:
            raise ValueError("Snapshot trigger chronology mismatch")
        released = [r for r in reviews if r["released_at_sequence"] <= sequence]
        materialized = materialize_confirmed_training_rows(
            public_events=public[:sequence],
            review_rows=released,
            retrain_decision=RetrainDecision.from_dict(trigger["decision"]),
            verified_historical_reviews=tuple(ReviewRecord.from_dict(r) for r in released),
        )
        train = _normalize_rows(materialized.rows, source="reconstructed_released_reviews")
        replay = _sample_replay(
            _normalize_rows(pool, source="historical_replay_pool"),
            old_intents=set(manifest["old_intents"]),
            oos_label="oos",
            per_intent=manifest["replay_per_old_intent"],
            oos_samples=protocol["training"]["data"]["replay_oos_samples"],
            seed=protocol["review"]["seed"],
        )
        checks = {}
        for name, rows in [("train.jsonl", train), ("replay.jsonl", replay)]:
            digest = hashlib.sha256(jsonl_bytes(rows)).hexdigest()
            expected = manifest["artifact_sha256"][name]
            if digest != expected:
                raise ValueError(
                    f"{sequence}: reconstructed {name} hash differs: {digest} != {expected}"
                )
            checks[name] = digest
        if dict(Counter(r["label"] for r in train)) != manifest["new_intent_train_counts"]:
            raise ValueError("Reconstructed label counts differ")
        records = source.rows(directory / "evidence/old_predictions.jsonl")
        records += source.rows(directory / "evidence/new_predictions.jsonl")
        cycle = {
            "sequence": sequence,
            "candidate": manifest["candidate_version"],
            "champion": manifest["champion_version"],
            "accepted": decision["accepted"],
            "gate_reasons": decision["reasons"],
            "source": str(directory),
            "new_counts": manifest["new_intent_train_counts"],
            "old_intents": manifest["old_intents"],
            "reconstructed_sha256": checks,
            "train": train,
            "replay": replay,
            "parent_pool": list(pool),
            "classification_evidence": records,
            "decision": decision,
        }
        cycles.append(cycle)
        if decision["accepted"]:
            pool += train
    return cycles, pool


def nearest_examples(queries: list[dict], pool: list[dict], training: list[dict]) -> None:
    """Lexical retrieval only. Similarity is neither semantic proof nor confidence."""
    corpus = pool + training
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    matrix = vectorizer.fit_transform([r["text"] for r in corpus])
    scores = (vectorizer.transform([r["text"] for r in queries]) @ matrix.T).toarray()
    for query, values in zip(queries, scores, strict=True):
        groups = {
            "same_label_pool": [
                i for i, r in enumerate(pool) if r["label"] == query["resolved_label"]
            ],
            "same_label_training_batch": [
                len(pool) + i
                for i, r in enumerate(training)
                if r["label"] == query["resolved_label"]
            ],
            "predicted_label_pool": [
                i for i, r in enumerate(pool) if r["label"] == query["predicted_label"]
            ],
        }
        query["lexical_neighbors"] = {}
        for name, indices in groups.items():
            ranked = sorted(indices, key=lambda i: (-values[i], row_id(corpus[i])))[:3]
            query["lexical_neighbors"][name] = [
                {
                    "sample_id": row_id(corpus[i]),
                    "text": corpus[i]["text"],
                    "label": corpus[i]["label"],
                    "char_tfidf_similarity": float(values[i]),
                }
                for i in ranked
            ]
        query["same_label_pool_count"] = len(groups["same_label_pool"])
        query["same_label_training_batch_count"] = len(groups["same_label_training_batch"])


def audit(root: Path) -> dict:
    source = Sources(root)
    lock = load_lock(source.track("configs/full_stream_continuation_lock.json"), root)
    protocol = lock["protocol"]
    state = source.read(BASE / "remote-state.json")
    inspected = inspect_checkpoint(
        root / BASE / "checkpoint",
        state["resume_checkpoint"],
        source.track(DATA / "stream.jsonl"),
        protocol,
    )
    for name in state["resume_checkpoint"]["checkpoint"]["files"]:
        source.track(BASE / "checkpoint" / name)
    public = source.rows(DATA / "stream.jsonl")
    reviews = source.rows(BASE / "checkpoint/resolved-reviews.jsonl")
    events = {e.event_id: e for e in inspected["events"]}
    sequences = {r["event_id"]: i for i, r in enumerate(public, 1)}
    # Oracle is used only for retrospective source-ID lineage and stage display.
    # Review labels and release times remain the sole source of training labels.
    lineage = {r["event_id"]: r for r in source.rows(DATA / "oracle.jsonl")}
    schema = source.read(BASE / "champion/label_schema.json")
    supported = {r["name"] for r in schema["intents"]}
    live_public = [
        {"event_id": r["event_id"], "text": r["text"], "timestamp": events[r["event_id"]].timestamp}
        for r in public
    ]
    cycles, pool = reconstruct_cycles(root, source, reviews, live_public, protocol)
    champion = state["active_transition"]["model_version"]
    corrections = []
    for review in reviews:
        if (
            review["result"] != "EXISTING_INTENT"
            or review["predicted_label"] == review["resolved_label"]
        ):
            continue
        event = events[review["sample_id"]]
        text = normalize_text(event.text)
        aliases = {review["sample_id"], lineage[review["sample_id"]]["source_sample_id"]}
        usage = []
        for cycle in cycles:
            for part in ["train", "replay"]:
                matches = [
                    r
                    for r in cycle[part]
                    if row_id(r) in aliases or normalize_text(r["text"]) == text
                ]
                if matches:
                    usage.append(
                        {
                            "sequence": cycle["sequence"],
                            "part": part,
                            "matches": [row_id(r) for r in matches],
                            "after_review_release": cycle["sequence"]
                            >= review["released_at_sequence"],
                        }
                    )
        initial_matches = [
            r
            for r in cycles[0]["parent_pool"]
            if row_id(r) in aliases or normalize_text(r["text"]) == text
        ]
        corrections.append(
            {
                **review,
                "arrival_sequence": sequences[review["sample_id"]],
                "source_sample_id": lineage[review["sample_id"]]["source_sample_id"],
                "text": event.text,
                "is_ood": event.is_ood,
                "ood_score": event.ood_score,
                "final_outcome": (
                    "known_rejected_with_wrong_raw_label"
                    if event.is_ood
                    else "accepted_wrong_intent"
                ),
                "current_champion_at_arrival": review["source_model_version"] == champion,
                "historical_snapshot_usage": usage,
                "present_in_initial_training_pool": bool(initial_matches),
                "has_later_training_opportunity": any(
                    c["sequence"] >= review["released_at_sequence"] for c in cycles
                ),
            }
        )
    for model in sorted({r["source_model_version"] for r in corrections}):
        group = [r for r in corrections if r["source_model_version"] == model]
        trained = next((c for c in cycles if c["candidate"] == model and c["accepted"]), None)
        reference_pool = (
            trained["parent_pool"] + trained["train"] if trained else cycles[0]["parent_pool"]
        )
        training = trained["train"] + trained["replay"] if trained else cycles[0]["parent_pool"]
        nearest_examples(group, reference_pool, training)
    new_labels = {r["resolved_label"] for r in reviews if r["result"] == "NEW_INTENT"}
    backlog = []
    for label in sorted(new_labels - supported):
        rr = sorted(
            [r for r in reviews if r["resolved_label"] == label],
            key=lambda r: (r["released_at_sequence"], r["sample_id"]),
        )
        history = []
        unique_train_ids = set()
        for cycle in cycles:
            if label not in cycle["new_counts"]:
                continue
            unique_train_ids.update(row_id(r) for r in cycle["train"] if r["label"] == label)
            history.append(
                {
                    "sequence": cycle["sequence"],
                    "candidate": cycle["candidate"],
                    "train_count": cycle["new_counts"][label],
                    "accepted": cycle["accepted"],
                    "gate_reasons": cycle["gate_reasons"],
                    "classification": evidence_for_intent(cycle["classification_evidence"], label),
                }
            )
        ready_at = rr[4]["released_at_sequence"] if len(rr) >= 5 else None
        backlog.append(
            {
                "intent": label,
                "origin_stage": lineage[rr[0]["sample_id"]]["origin_stage"],
                "confirmed_count": len(rr),
                "strata": dict(Counter(r["stratum"] for r in rr)),
                "first_review_release": rr[0]["released_at_sequence"],
                "fifth_review_release": ready_at,
                "unique_samples_actually_trained": len(unique_train_ids),
                "history": history,
                "status": classify_backlog(
                    len(rr), bool(history), ready_at, cycles[-1]["sequence"]
                ),
            }
        )
    if (
        len(reviews) != 1150
        or len(corrections) != 38
        or len(supported) != 117
        or len(backlog) != 33
    ):
        raise ValueError("Historical population differs; do not reuse conclusions")
    current = [
        r for r in corrections if r["current_champion_at_arrival"] and r["stratum"] == "DISCOVERY"
    ]
    result = {
        "evaluation_mode": "retrospective_development_diagnosis",
        "independent_confirmation": False,
        "champion": champion,
        "sequence_cutoff": 6000,
        "last_training_trigger": cycles[-1]["sequence"],
        "review_counts": dict(Counter(r["result"] for r in reviews)),
        "correction_counts": {
            "total": len(corrections),
            "unique_normalized_texts": len({normalize_text(r["text"]) for r in corrections}),
            "by_stratum": dict(Counter(r["stratum"] for r in corrections)),
            "by_final_outcome": dict(Counter(r["final_outcome"] for r in corrections)),
            "current_champion_discovery": len(current),
            "current_champion_discovery_outcomes": dict(
                Counter(r["final_outcome"] for r in current)
            ),
            "with_any_snapshot_match": sum(
                bool(r["historical_snapshot_usage"]) for r in corrections
            ),
            "with_later_training_opportunity": sum(
                r["has_later_training_opportunity"] for r in corrections
            ),
        },
        "backlog_status_counts": dict(Counter(r["status"] for r in backlog)),
        "corrections": corrections,
        "backlog": backlog,
        "cycles": [
            {
                k: v
                for k, v in c.items()
                if k
                not in {"train", "replay", "parent_pool", "classification_evidence", "decision"}
            }
            for c in cycles
        ],
        "source_sha256": source.hashes,
        "limits": [
            "Review selection is targeted; error rates are not traffic error estimates.",
            "Raw generation is available for stream events; historical paired evidence stores post-rejection labels.",
            "Lexical retrieval is descriptive and does not establish missing semantic coverage.",
            "Known labels reviewed under older champions are not evidence of errors by the current champion.",
            "No cached CLINC evaluation is claimed to be a fresh independent holdout.",
        ],
    }
    return {"result": result, "cycles": cycles, "pool": pool, "public": public, "reviews": reviews}


def render_report(result: dict) -> str:
    counts = result["correction_counts"]
    lines = [
        "# Audit phản hồi review và intent chưa phục vụ",
        "",
        "Chẩn đoán từ cache ngày 23/10/2026. Giữ champion và protocol lịch sử; không chạy GPU.",
        "",
        "## 1 Phản hồi sửa lỗi",
        "",
        (
            f"Có {counts['total']} lượt review intent đã hỗ trợ khác nhãn dự đoán, "
            f"tương ứng {counts['unique_normalized_texts']} nội dung khác nhau. "
            f"Trong đó {counts['by_final_outcome'].get('accepted_wrong_intent', 0)} câu được chấp nhận với nhãn sai; "
            f"{counts['by_final_outcome'].get('known_rejected_with_wrong_raw_label', 0)} câu known bị từ chối và đồng thời có nhãn thô sai."
        ),
        "",
        (
            f"Có {counts['with_any_snapshot_match']} câu trùng ID hoặc nội dung chuẩn hóa với train/replay trong bảy snapshot đã kiểm tra. "
            f"Có {counts['with_later_training_opportunity']} câu trả review trước ít nhất một lần train sau đó. "
            "Không coi câu đến sau lần train cuối là dữ liệu bị bỏ qua tại một lần train đã diễn ra."
        ),
        "",
        (
            "Tái dựng train/replay của cả bảy vòng và đối chiếu hash với manifest gốc. "
            "Nhánh NEW_INTENT không đưa các review sửa intent cũ vào dữ liệu mới; replay lịch sử cũng không tự bổ sung những review này."
        ),
        "",
        "### Các lỗi discovery của champion cuối",
        "",
        "| ID | Nhãn xác nhận | Nhãn thô | Kết quả phục vụ | Trả review ở request |",
        "|---|---|---|---|---:|",
    ]
    for r in result["corrections"]:
        if r["current_champion_at_arrival"] and r["stratum"] == "DISCOVERY":
            lines.append(
                f"| {r['sample_id']} | {r['resolved_label']} | {r['predicted_label']} | {r['final_outcome']} | {r['released_at_sequence']} |"
            )
    lines += [
        "",
        (
            "Nội dung và ba ví dụ gần nhất theo từ/ngữ đoạn ở kho lịch sử, batch train cộng replay của đúng model phát sinh lỗi, "
            "và intent dự đoán sai nằm trong `corrections.jsonl`. "
            "Intent vừa được thêm có mẫu trong train mới, không nhất thiết có trong replay; không nhầm việc này với thiếu ví dụ. "
            "Điểm tương đồng chỉ hỗ trợ đọc đối chiếu; không phải xác suất nhãn đúng."
        ),
        "",
        "## 2 Backlog 33 intent",
        "",
        "| Intent | Review | Mẫu khác nhau đã train | Vòng train | Đúng sau reject ở vòng gần nhất | Trạng thái |",
        "|---|---:|---:|---|---|---|",
    ]
    labels = {
        "fewer_than_five_confirmed": "Dưới 5 mẫu",
        "trained_but_candidate_rejected_g4": "Đã train; candidate bị G4 chặn",
        "became_ready_after_last_training_trigger": "Đủ 5 mẫu sau lần train cuối",
        "ready_but_untrained_requires_investigation": "Cần kiểm tra điều kiện policy khác",
    }
    for r in result["backlog"]:
        last = r["history"][-1]["classification"] if r["history"] else None
        metric = f"{last['correct_after_rejection']}/{last['n']}" if last else "Chưa đo"
        cycles = ", ".join(str(x["sequence"]) for x in r["history"]) or "—"
        lines.append(
            f"| {r['intent']} | {r['confirmed_count']} | {r['unique_samples_actually_trained']} | {cycles} | {metric} | {labels[r['status']]} |"
        )
    lines += [
        "",
        (
            "Các mẫu tích lũy qua nhiều vòng chỉ được đếm một lần. Cột chất lượng là recall từng intent trên "
            "classification slice đã xem trước đây, sau từ chối; không phải xác nhận độc lập hay metric raw trước reject."
        ),
        "",
        "## Giới hạn và tái lập",
        "",
        (
            "Review discovery được chọn có chủ đích, nên không dùng tỷ lệ lỗi trong nhóm này làm tỷ lệ lỗi traffic. "
            "Các nhãn oracle chưa được trả không tham gia dữ liệu train tái dựng. Oracle chỉ dùng hậu nghiệm để đối chiếu ID nguồn và origin stage."
        ),
        "",
        (
            "Chạy `python -m pipelines.audit_review_backlog --output <thư mục mới>` từ môi trường của dự án. "
            "Mã từ chối ghi đè báo cáo đã có; nguồn được lưu hash trong `audit.json`."
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory; historical reports are immutable")
    bundle = audit(ROOT)
    result = bundle["result"]
    args.output.mkdir(parents=True)
    (args.output / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (args.output / "corrections.jsonl").write_bytes(jsonl_bytes(result["corrections"]))
    (args.output / "backlog.jsonl").write_bytes(jsonl_bytes(result["backlog"]))
    (args.output / "report.md").write_text(render_report(result))
    print(
        json.dumps(
            {k: result[k] for k in ["review_counts", "correction_counts", "backlog_status_counts"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
