"""Leakage and budget checks for the offline reviewed-replay proposal."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from intent_mlops.retraining.review_pilot import append_review, load_tasks, summarize_reviews
from intent_mlops.retraining.review_replay import replace_one_reviewed_example
from pipelines.audit_review_backlog import classify_backlog, evidence_for_intent
from pipelines.review_confirmation import validate_rows


def replay_case():
    replay = [
        {"sample_id": "s1", "text": "send my location to bob", "label": "share_location"},
        {"sample_id": "s2", "text": "send my location to dan", "label": "share_location"},
        {"sample_id": "s3", "text": "share gps coordinates with jane", "label": "share_location"},
        {"sample_id": "t1", "text": "when should i change tires", "label": "tire_change"},
        {"sample_id": "o1", "text": "outside scope example", "label": "oos"},
    ]
    review = {
        "sample_id": "review1",
        "source_sample_id": "source1",
        "text": "give my coordinates to the tow truck",
        "resolved_label": "share_location",
        "predicted_label": "tire_change",
        "released_at_sequence": 30,
        "source_model_version": "champion1",
        "stratum": "DISCOVERY",
        "result": "EXISTING_INTENT",
    }
    return replay, review


def replace(replay, review, **kw):
    return replace_one_reviewed_example(
        replay,
        review,
        cutoff=40,
        old_intents={"share_location", "tire_change"},
        excluded_texts=kw.get("excluded_texts", set()),
    )


def test_one_change_preserves_order_other_classes_and_input():
    replay, review = replay_case()
    original = deepcopy(replay)
    result, change = replace(replay, review)
    assert replay == original
    assert sum(a != b for a, b in zip(result, replay, strict=True)) == 1
    assert result[3:] == replay[3:]
    assert len(result) == len(replay)
    assert result[change["slot"]]["label"] == "share_location"
    assert result[change["slot"]]["review_released_at_sequence"] == 30


@pytest.mark.parametrize(
    "field,value",
    [
        ("stratum", "RANDOM_AUDIT"),
        ("result", "NEW_INTENT"),
        ("released_at_sequence", 41),
        ("resolved_label", "unsupported"),
        ("predicted_label", "share_location"),
    ],
)
def test_replay_refuses_audit_future_unknown_or_uncorrected_label(field, value):
    replay, review = replay_case()
    review[field] = value
    with pytest.raises(ValueError):
        replace(replay, review)


def test_overlap_is_detected_despite_changed_case_and_whitespace():
    replay, review = replay_case()
    with pytest.raises(ValueError, match="overlaps"):
        replace(replay, review, excluded_texts={" GIVE  MY COORDINATES TO THE TOW TRUCK "})
    review["text"] = " SEND my location to bob "
    with pytest.raises(ValueError, match="already represented"):
        replace(replay, review)


def test_backlog_ready_after_cutoff_is_not_a_failed_learning_case():
    assert classify_backlog(5, False, 5798, 5541) == "became_ready_after_last_training_trigger"
    assert classify_backlog(8, True, 4295, 5541) == "trained_but_candidate_rejected_g4"
    assert classify_backlog(4, False, None, 5541) == "fewer_than_five_confirmed"


def test_classification_recall_includes_rejection_without_inventing_raw_prediction():
    evidence = [
        {"true_label": "a", "candidate_label": "a"},
        {"true_label": "a", "candidate_label": "oos"},
        {"true_label": "b", "candidate_label": "a"},
    ]
    metric = evidence_for_intent(evidence, "a")
    assert metric["n"] == 2
    assert metric["recall_after_rejection"] == 0.5
    assert metric["wrong_labels_after_rejection"] == {"oos": 1}
    assert metric["raw_classification_before_rejection"].startswith("not_available")


def pilot_fixture(tmp_path):
    tasks = [
        {
            "task_id": "t1",
            "text": "a question",
            "condition": "assisted",
            "suggested_label": "wrong",
            "examples": [],
        }
    ]
    (tmp_path / "tasks.jsonl").write_text(json.dumps(tasks[0]) + "\n")
    (tmp_path / "labels.json").write_text(json.dumps({"labels": ["right", "wrong"]}))
    tasks, _, digest = load_tasks(tmp_path)
    record = {
        "task_id": "t1",
        "condition": "assisted",
        "reviewer_id": "r1",
        "selected_label": "right",
        "active_seconds": 3.2,
    }
    return tasks, digest, record


def test_pilot_never_invents_empty_measurements_and_tracks_wrong_suggestion(tmp_path):
    tasks, digest, record = pilot_fixture(tmp_path)
    references = [{"task_id": "t1", "reference_label": "right"}]
    empty = summarize_reviews(tasks, references, [], digest)
    assert empty["timing_status"] == "awaiting_human_review"
    assert empty["conditions"] == {}
    path = tmp_path / "session.jsonl"
    append_review(path, tasks=tasks, tasks_sha256=digest, record=record)
    with pytest.raises(ValueError, match="already completed"):
        append_review(path, tasks=tasks, tasks_sha256=digest, record=record)
    records = [json.loads(path.read_text())]
    result = summarize_reviews(tasks, references, records, digest)
    assert result["conditions"]["assisted"]["incorrect_suggestions_corrected"] == 1
    assert result["conditions"]["assisted"]["median_active_seconds"] == 3.2


def test_pilot_refuses_gold_in_ui_and_invalid_timing(tmp_path):
    tasks, digest, record = pilot_fixture(tmp_path)
    record["active_seconds"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        append_review(tmp_path / "s.jsonl", tasks=tasks, tasks_sha256=digest, record=record)
    (tmp_path / "tasks.jsonl").write_text(
        json.dumps({**tasks[0], "reference_label": "right"}) + "\n"
    )
    with pytest.raises(ValueError, match="Reference labels"):
        load_tasks(tmp_path)


def holdout_fixture():
    protocol = {
        "known_intents": ["share_location", "tire_change", "background"],
        "unsupported_intents": ["new"],
        "locked_at_utc": "2026-10-23T00:00:00+00:00",
        "total_rows": 5,
        "quotas": {
            "share_location": 1,
            "tire_change": 1,
            "other_known": 1,
            "true_oos": 1,
            "unsupported": 1,
        },
        "collection": {"source_types": ["prospective_user_request"]},
        "required_row_fields": [
            "sample_id",
            "text",
            "label",
            "source_type",
            "source_record_id",
            "source_group_id",
            "annotator_id",
            "collected_at_utc",
            "labels_blind_to_model",
            "benchmark_derived",
            "independent_collection_attested",
            "near_duplicate_reviewed",
        ],
    }
    rows = [
        {
            "sample_id": f"id{i}",
            "text": f"independent sentence {i}",
            "label": label,
            "source_type": "prospective_user_request",
            "source_record_id": f"record{i}",
            "source_group_id": f"group{i}",
            "annotator_id": "blind-reviewer",
            "collected_at_utc": "2026-10-24T00:00:00+00:00",
            "labels_blind_to_model": True,
            "benchmark_derived": False,
            "independent_collection_attested": True,
            "near_duplicate_reviewed": True,
        }
        for i, label in enumerate(["share_location", "tire_change", "background", "oos", "new"])
    ]
    return protocol, rows


def test_fresh_intake_pass_does_not_claim_software_proves_independence():
    protocol, rows = holdout_fixture()
    result = validate_rows(rows, protocol, set())
    assert result["rows"] == 5
    assert result["independence_proven_by_software"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "old_text_new_id",
        "same_conversation",
        "before_lock",
        "model_saw_labels",
        "missing_provenance",
        "missing_quota",
    ],
)
def test_fresh_intake_refuses_leakage_or_incomplete_collection(mutation):
    protocol, rows = holdout_fixture()
    excluded = set()
    if mutation == "old_text_new_id":
        excluded.add("independent sentence 0")
        rows[0]["text"] = " INDEPENDENT  SENTENCE 0 "
    elif mutation == "same_conversation":
        rows[1]["source_group_id"] = rows[0]["source_group_id"]
    elif mutation == "before_lock":
        rows[0]["collected_at_utc"] = "2026-10-22T00:00:00+00:00"
    elif mutation == "model_saw_labels":
        rows[0]["labels_blind_to_model"] = False
    elif mutation == "missing_provenance":
        rows[0]["independent_collection_attested"] = False
    else:
        rows.pop()
    with pytest.raises(ValueError):
        validate_rows(rows, protocol, excluded)


def test_streamlit_pilot_records_one_real_interaction_without_gold(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    tasks, _, _ = pilot_fixture(tmp_path)
    monkeypatch.setenv("INTENT_REVIEW_PILOT_DIR", str(tmp_path))
    monkeypatch.setenv("INTENT_REVIEW_PILOT_LOG_DIR", str(tmp_path / "sessions"))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "apps/review_pilot.py"))
    app.run()
    assert not app.exception
    app.text_input[0].input("test-reviewer").run()
    app.button[0].click().run()
    assert not app.exception
    assert "Nhãn gợi ý: wrong" in app.info[0].value
    app.selectbox[0].select("right").run()
    app.button[1].click().run()
    assert not app.exception
    recorded = json.loads(next((tmp_path / "sessions").glob("*.jsonl")).read_text())
    assert recorded["selected_label"] == "right"
    assert recorded["active_seconds"] > 0
    assert recorded["task_id"] == tasks[0]["task_id"]
