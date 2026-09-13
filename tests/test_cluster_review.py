import numpy as np
import pytest

from intent_mlops.retraining.cluster_review import ClusterReviewSelector
from intent_mlops.retraining.review_selection import ReviewCandidate, StratifiedReviewSelector
from intent_mlops.simulation.batch_replay import read_jsonl, replay_batch
from tests.test_batch_replay import make_batch, small_policy


def test_cluster_preserves_audit_and_covers_separated_groups():
    candidates = [ReviewCandidate(f"e{i:02}", "v0", "old", 1 - i * 0.001, 0.9) for i in range(24)]
    embeddings = {c.sample_id: np.eye(3)[i // 8] for i, c in enumerate(candidates)}
    kw = {"budget": 12, "audit_fraction": 0.25, "seed": 42}
    baseline = StratifiedReviewSelector(**kw).select(candidates)
    selector = ClusterReviewSelector(embeddings=embeddings, **kw)
    result = selector.select(candidates)
    audit = lambda selection: [
        r.to_dict() for r in selection.selected if r.stratum == "RANDOM_AUDIT"
    ]
    assert audit(result) == audit(baseline)
    assert len({r.candidate.sample_id for r in result.selected}) == 12
    discovery = [r for r in result.selected if r.stratum == "DISCOVERY"]
    assert {int(r.candidate.sample_id[1:]) // 8 for r in discovery[:3]} == {0, 1, 2}
    embeddings["unarrived_future"] = np.array([np.nan] * 3)
    assert selector.select(list(reversed(candidates))).to_dict() == result.to_dict()
    embeddings[discovery[0].candidate.sample_id] = np.zeros(3)
    with pytest.raises(ValueError, match="nonzero"):
        selector.select(candidates)


def test_full_horizon_preserves_first_trigger_and_delayed_labels(tmp_path):
    bundle, stream, oracle = make_batch(tmp_path)
    draft, settings, training = small_policy()
    result = replay_batch(
        bundle=bundle,
        stream=stream,
        oracle=oracle,
        output=tmp_path / "out",
        draft=draft,
        settings=settings,
        training_policy=training,
        stop_on_retrain=False,
    )
    assert result["events_processed"] == 12
    at = result["first_retrain_request"]["at_sequence"]
    assert at < 12
    confirmed = read_jsonl(tmp_path / "out/confirmed-new.jsonl")
    reviews = {r["sample_id"]: r for r in read_jsonl(tmp_path / "out/resolved-reviews.jsonl")}
    assert all(reviews[r["sample_id"]]["released_at_sequence"] <= at for r in confirmed)
    assert result["review_samples_pending"] > 0
