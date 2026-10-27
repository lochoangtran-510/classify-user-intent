import copy
import importlib.util
import json

import numpy as np
import pytest
import torch

from intent_mlops.retraining.unknown_objective import (
    UNKNOWN_ARMS,
    candidate_messages,
    completion_log_probabilities,
    encode_completion,
    encode_training_epoch,
    epoch_views,
)
from pipelines import run_unknown_stage1 as pipeline
from pipelines.analyze_unknown_stage1 import paired_decisions, screening_checks


def fixture_rows():
    labels = ["a", "b", "c", "d", "e", "f"]
    rows = [
        {"source_sample_id": f"{label}-{i}", "text": f"utterance {label} {i}", "label": label}
        for label in [*labels, "oos"]
        for i in range(5)
    ]
    return rows, labels


def test_rotating_views_keep_exposure_and_only_change_declared_subset_slots():
    rows, labels = fixture_rows()
    known_exposure = {r["source_sample_id"]: 0 for r in rows if r["label"] != "oos"}
    for epoch in range(3):
        control = epoch_views(rows, labels, "candidate_ce", 42, epoch)
        treated = epoch_views(rows, labels, "candidate_unknown", 42, epoch)
        assert treated == epoch_views(rows, labels, "candidate_unknown", 42, epoch)
        assert len(control) == len(treated) == len(rows)
        for row, a, b in zip(rows, control, treated, strict=True):
            assert a["source_sample_id"] == b["source_sample_id"] == row["source_sample_id"]
            assert set(a["candidates"]) <= set(labels) and set(b["candidates"]) <= set(labels)
            assert len(a["candidates"]) == len(b["candidates"])
            assert a["target"] == row["label"]
            if b["kind"] == "subset_excluded":
                assert row["label"] not in b["candidates"] and b["target"] == "oos"
                assert (
                    sum(x != y for x, y in zip(a["candidates"], b["candidates"], strict=True)) == 1
                )
            else:
                assert a == b
            if row["label"] != "oos" and b["kind"] == "full":
                known_exposure[row["source_sample_id"]] += 1
    assert min(known_exposure.values()) >= 1
    with pytest.raises(ValueError, match="Hidden"):
        epoch_views(
            rows + [{"source_sample_id": "x", "text": "x", "label": "hidden"}],
            labels,
            "candidate_unknown",
            42,
            0,
        )


def test_completion_likelihood_causal_mask_and_equal_row_weight_have_gradients():
    logits = torch.tensor(
        [
            [[2.0, 0, -1], [0, 3, 1], [1, 2, 0], [0, 0, 1]],
            [[2.0, 1, 0], [0, 1, 2], [2, 0, 1], [0, 1, 0]],
        ],
        requires_grad=True,
    )
    targets = torch.tensor([[-100, -100, 2, 1], [-100, 1, -100, -100]])
    logp = logits.log_softmax(-1)
    expected = torch.stack([(logp[0, 1, 2] + logp[0, 2, 1]) / 2, logp[1, 0, 1]])
    actual = completion_log_probabilities(logits, targets)
    torch.testing.assert_close(actual, expected)
    (-actual.mean()).backward()
    assert torch.count_nonzero(logits.grad[0, 0]) == 0
    assert torch.count_nonzero(logits.grad[0, 1]) > 0
    assert torch.count_nonzero(logits.grad[1, 1:]) == 0
    with pytest.raises(ValueError, match="Every row"):
        completion_log_probabilities(logits, torch.full((2, 4), -100))


@pytest.mark.local_artifact("runtime/experiments/intent-exclusion-development-v4/download/intent_exclusion/fold_1/stage0/tokenizer.json")
def test_real_tokenizer_keeps_complete_targets_and_rejects_truncation():
    tokenizer = pipeline.LocalTokenizer(pipeline.PARENT_OUTPUT / "fold_1/stage0")
    messages = candidate_messages("check my balance", ["balance", "transfer", "card", "loan"])
    full, start, suffix = encode_completion(tokenizer, messages, "oos", 1024)
    assert full[start:] == suffix and suffix[-1] == tokenizer.eos_token_id
    assert tokenizer.tokenizer.decode(suffix, skip_special_tokens=True).strip() == "oos"
    with pytest.raises(ValueError, match="truncated"):
        encode_completion(tokenizer, messages, "oos", start)
    rows, labels = fixture_rows()
    encoded, audit = encode_training_epoch(
        rows, labels, "candidate_unknown", 42, 0, tokenizer, 1024
    )
    assert audit["counts"]["rows"] == len(rows)
    assert audit["counts"]["input_tokens"] == sum(len(r["full"]) for r in encoded)
    assert audit["counts"]["unknown_targets"] > audit["counts"]["historical_oos_rows"]


def test_screening_cannot_accept_skipped_updates_or_recall_gain_at_excess_fpr():
    row = {
        "known_fpr_upper": 0.02,
        "pseudo": {"flagged": 10},
        "ood_f1": 0.8,
        "generated_old_macro_f1": 0.9,
        "generated_new_macro_f1": 0.9,
    }
    folds = [
        {
            "valid_pair": True,
            "arms": {
                arm: {
                    score: {"methods": {"tolerance_95pct": copy.deepcopy(row)}}
                    for score in ["prototype_cosine", "unknown_margin"]
                }
                for arm in UNKNOWN_ARMS
            },
        }
        for _ in range(5)
    ]
    config = {
        "primary_calibration": "tolerance_95pct",
        "screening": {"known_fpr_upper_all_folds_below": 0.03},
    }
    assert not screening_checks(folds, config)["pseudo_total_strictly_above_matched_ce_cosine"]
    candidate = folds[0]["arms"]["candidate_unknown"]["unknown_margin"]["methods"][
        "tolerance_95pct"
    ]
    candidate["pseudo"]["flagged"] = 12
    assert all(screening_checks(folds, config).values())
    candidate["known_fpr_upper"] = 0.03001
    assert not screening_checks(folds, config)["known_fpr_upper_all_folds_below_3pct"]
    folds[1]["valid_pair"] = False
    assert not screening_checks(folds, config)["all_pairs_have_zero_skipped_optimizer_updates"]


def test_paired_ids_only_count_audit_hidden_rows():
    result = paired_decisions(
        ["a", "b", "c", "d"],
        np.array(["hidden", "hidden", "known", "hidden"]),
        np.array([False, False, False, True]),
        ["hidden"],
        np.array([True, False, False, False]),
        np.array([False, True, True, True]),
    )
    assert result["lost"]["ids"] == ["a"]
    assert result["gained"]["ids"] == ["b"]


@pytest.mark.local_artifact("runtime/experiments/contrastive-stage1-development-v1/lock.json")
def test_real_preflight_and_standalone_worker_keep_audit_labels_out(tmp_path):
    destination = tmp_path / "unknown"
    plan = pipeline.prepare(destination, owner="test-owner", slug="test-unknown")
    assert pipeline.verify_lock(destination)[0] == plan
    spec = importlib.util.spec_from_file_location("unknown_worker", destination / "job/run.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    data = worker.payload()
    assert "calibration_ids" not in worker.CONFIG
    assert "old_labels" not in worker.CONFIG
    assert all(set(r) == {"source_sample_id", "text"} for r in data["evaluation"])
    assert worker.CONFIG["arms"] == UNKNOWN_ARMS
    assert worker.CONFIG["training"]["stage1_epochs"] == 3
    assert (destination / "job/run.py").stat().st_size < 1_000_000
    for episode in data["episodes"]:
        for arm in UNKNOWN_ARMS:
            audits = plan["training_preflight"][episode["name"]][arm]
            assert len(audits) == 3
            assert all(a["max_input_tokens"] <= 1024 for a in audits)
            assert all(a["counts"]["rows"] == len(episode["stage1"]) for a in audits)
            if arm == "candidate_ce":
                assert all(a["counts"]["unknown_targets"] == 25 for a in audits)
            else:
                assert all(a["counts"]["unknown_targets"] > 25 for a in audits)
        assert not set(episode["hidden_intents"]) & set(episode["labels"])
    metadata = json.loads((destination / "job/kernel-metadata.json").read_text())
    assert metadata["is_private"] and metadata["kernel_sources"] == [pipeline.PARENT_KERNEL]
    with pytest.raises(ValueError, match="never overwrite"):
        pipeline.prepare(destination)
    (destination / "job/run.py").write_text("tampered")
    with pytest.raises(ValueError, match="Job changed"):
        pipeline.verify_lock(destination)
