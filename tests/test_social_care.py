from __future__ import annotations

import ast
import importlib.util
import json
import sqlite3
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from apps.social_care.main import create_app
from intent_mlops.inference.modal_gateway import ModalPrototypeGateway
from intent_mlops.social_care.catalog import (
    DEFAULT_V6_OOD_THRESHOLD,
    DEMO_POSTS,
    decide_comment_action,
    get_model_scope_info,
    resolve_v6_manifest_path,
)
from intent_mlops.social_care.clustering import DEFAULT_FASTEMBED_CACHE, OODClusterer
from intent_mlops.social_care.engine import SocialCareEngine
from intent_mlops.social_care.evidence_loader import DEFAULT_ARTIFACTS_DIR, load_history_6000
from intent_mlops.social_care.store import SocialCareStore
from intent_mlops.social_care.translator import SocialCareTranslator, detect_language
from pipelines.seed_social_care_demo import DEFAULT_TEST_POOL, seed_social_care_demo


def test_translator_direct_en_online_cache_and_offline_fallback(tmp_path: Path) -> None:
    store = SocialCareStore(tmp_path / "demo.db")
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json=[[["How much carry on luggage can I bring?", "Hành lý xách tay mang được bao nhiêu kg?", None, None]]],
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    translator = SocialCareTranslator(store=store, enable_online=True, http_client=client)

    en_res = translator.translate("What is the flight status of VN123?")
    assert en_res.detected_lang == "en"
    assert en_res.provider == "direct_en"
    assert en_res.normalized_en_text == "What is the flight status of VN123?"
    assert calls == 0

    vi_first = translator.translate("Hành lý xách tay mang được bao nhiêu kg?")
    assert vi_first.detected_lang == "vi"
    assert vi_first.provider == "google_gtx"
    assert vi_first.normalized_en_text == "How much carry on luggage can I bring?"
    assert vi_first.cached is False
    assert calls == 1

    # Second identical Vietnamese query must hit SQLite cache with 0 HTTP calls.
    vi_second = translator.translate("Hành lý xách tay mang được bao nhiêu kg?")
    assert vi_second.detected_lang == "vi"
    assert vi_second.provider == "cache"
    assert vi_second.cached is True
    assert vi_second.normalized_en_text == "How much carry on luggage can I bring?"
    assert calls == 1

    # Simulated network failure falls back cleanly to offline phrasebook.
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("network offline")

    offline_client = httpx.Client(transport=httpx.MockTransport(failing_handler))
    offline_translator = SocialCareTranslator(
        store=store,
        enable_online=True,
        http_client=offline_client,
    )
    fallback_res = offline_translator.translate("Tôi muốn đặt phòng khách sạn ở Đà Nẵng")
    assert fallback_res.detected_lang == "vi"
    assert fallback_res.provider == "offline_phrasebook"
    assert "hotel" in fallback_res.normalized_en_text.lower()

    # Unaccented Vietnamese is detected and normalized too.
    assert detect_language("toi muon dat ban toi nay") == "vi"

    # Verify translator.py has zero heavy ML imports via AST inspection.
    import intent_mlops.social_care.translator as translator_mod

    tree = ast.parse(Path(translator_mod.__file__).read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots.isdisjoint({"transformers", "sentencepiece", "torch"})


def test_store_wal_tables_crud_and_analytics(tmp_path: Path) -> None:
    db_path = tmp_path / "social_care.db"
    store = SocialCareStore(db_path)

    with sqlite3.connect(str(db_path)) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

    expected_tables = {
        "posts",
        "comments",
        "tickets",
        "review_items",
        "monitoring_windows",
        "mlops_cycles",
        "active_serving_state",
        "translation_cache",
    }
    assert expected_tables.issubset(tables)

    for post in DEMO_POSTS:
        store.upsert_post(post)
    assert len(store.list_posts()) == 4

    # 1) Auto-reply comment
    auto_dec = decide_comment_action(
        predicted_intent="carry_on",
        predicted_domain="travel",
        is_ood=False,
        detected_lang="vi",
        original_text="Hành lý xách tay được mấy kg?",
    )
    assert auto_dec.action_type == "AUTO_REPLY"
    store.insert_comment(
        {
            "comment_id": "cmt-1",
            "post_id": "post-travel-flights",
            "author_name": "Lan",
            "source_channel": "web_live",
            "original_text": "Hành lý xách tay được mấy kg?",
            "detected_lang": "vi",
            "normalized_en_text": "How much carry on luggage am I allowed?",
            "translation_provider": "offline_phrasebook",
            "model_version": "candidate-auto-807e6fe469bb45b3",
            "inference_source": "local_fallback_calibrated",
            "predicted_intent": "carry_on",
            "predicted_domain": "travel",
            "ood_score": 0.04,
            "ood_threshold": DEFAULT_V6_OOD_THRESHOLD,
            "is_ood": 0,
            "action_type": auto_dec.action_type,
            "reply_text": auto_dec.reply_text,
            "latency_ms": 14.2,
        }
    )

    # 2) Urgent ticket comment
    ticket_dec = decide_comment_action(
        predicted_intent="card_declined",
        predicted_domain="credit_cards",
        is_ood=False,
        detected_lang="en",
        original_text="My card was declined twice!",
    )
    assert ticket_dec.action_type == "URGENT_TICKET"
    ticket_id = store.next_ticket_id()
    store.insert_comment(
        {
            "comment_id": "cmt-2",
            "post_id": "post-payment-cards",
            "author_name": "Alex",
            "source_channel": "web_live",
            "original_text": "My card was declined twice!",
            "detected_lang": "en",
            "normalized_en_text": "My card was declined twice!",
            "translation_provider": "direct_en",
            "model_version": "candidate-auto-807e6fe469bb45b3",
            "inference_source": "local_fallback_calibrated",
            "predicted_intent": "card_declined",
            "predicted_domain": "credit_cards",
            "ood_score": 0.05,
            "ood_threshold": DEFAULT_V6_OOD_THRESHOLD,
            "is_ood": 0,
            "action_type": ticket_dec.action_type,
            "reply_text": ticket_dec.reply_text,
            "ticket_id": ticket_id,
            "latency_ms": 18.0,
        }
    )
    store.insert_ticket(
        {
            "ticket_id": ticket_id,
            "comment_id": "cmt-2",
            "department": ticket_dec.ticket_department or "PAYMENT_CARDS",
            "priority": ticket_dec.ticket_priority or "URGENT",
            "predicted_intent": "card_declined",
            "summary": ticket_dec.ticket_summary or "Card declined",
        }
    )
    updated_ticket = store.update_ticket_status(
        ticket_id, status="IN_PROGRESS", assigned_note="Checking payment gateway"
    )
    assert updated_ticket is not None
    assert updated_ticket["status"] == "IN_PROGRESS"

    # 3) OOD Block comment + review item
    ood_dec = decide_comment_action(
        predicted_intent="oos",
        predicted_domain="out_of_scope",
        is_ood=True,
        detected_lang="en",
        original_text="I want to book a hotel in Da Nang",
    )
    assert ood_dec.action_type == "OOD_BLOCK"
    assert ood_dec.reply_text is None
    store.insert_comment(
        {
            "comment_id": "cmt-3",
            "post_id": "post-travel-flights",
            "author_name": "Maya",
            "source_channel": "web_live",
            "original_text": "I want to book a hotel in Da Nang",
            "detected_lang": "en",
            "normalized_en_text": "I want to book a hotel in Da Nang",
            "translation_provider": "direct_en",
            "model_version": "candidate-auto-807e6fe469bb45b3",
            "inference_source": "local_fallback_calibrated",
            "predicted_intent": "oos",
            "predicted_domain": "out_of_scope",
            "ood_score": 0.23,
            "ood_threshold": DEFAULT_V6_OOD_THRESHOLD,
            "is_ood": 1,
            "action_type": ood_dec.action_type,
            "reply_text": ood_dec.reply_text,
            "latency_ms": 15.0,
        }
    )
    store.insert_review_item(
        {
            "review_id": "rev-1",
            "comment_id": "cmt-3",
            "cluster_id": "cluster-hotel",
            "normalized_en_text": "I want to book a hotel in Da Nang",
            "original_text": "I want to book a hotel in Da Nang",
            "ood_score": 0.23,
        }
    )
    confirmed_count = store.confirm_review_items(
        cluster_id="cluster-hotel",
        confirmed_label="book_hotel",
    )
    assert confirmed_count == 1
    assert store.get_confirmed_intent_counts() == {"book_hotel": 1}

    store.upsert_monitoring_window(
        {
            "window_id": "demo-window-0001",
            "window_index": 1,
            "sample_count": 3,
            "ood_count": 1,
            "ood_rate": 0.3333,
            "auto_reply_rate": 0.3333,
            "drift_alert": 1,
            "model_version": "candidate-auto-807e6fe469bb45b3",
        }
    )
    store.save_serving_state(
        {
            "active_alias": "v6",
            "model_version": "candidate-auto-807e6fe469bb45b3",
            "schema_version": "schema-auto-807e6fe469bb45b3",
            "intent_count": 117,
            "ood_threshold": DEFAULT_V6_OOD_THRESHOLD,
            "extra_learned_intents": [],
            "inference_mode": "modal_with_fallback",
            "auto_scheduler_enabled": 0,
            "mlflow_champion_version": "7",
        }
    )
    state = store.get_serving_state()
    assert state is not None
    assert state["intent_count"] == 117

    analytics = store.get_analytics_summary()
    assert analytics["total_comments"] == 3
    assert analytics["auto_reply_count"] == 1
    assert analytics["urgent_ticket_count"] == 1
    assert analytics["ood_block_count"] == 1
    assert analytics["drift_alert"] is True


def test_cluster_ood_items_with_sklearn_and_local_fastembed(tmp_path: Path) -> None:
    items = [
        {
            "review_id": "r1",
            "comment_id": "c1",
            "normalized_en_text": "I want to book a hotel room in Da Nang",
            "original_text": "Tôi muốn đặt phòng khách sạn ở Đà Nẵng",
            "ood_score": 0.24,
            "review_status": "PENDING",
        },
        {
            "review_id": "r2",
            "comment_id": "c2",
            "normalized_en_text": "Book a hotel room for 2 nights near the beach",
            "original_text": "Book a hotel room for 2 nights near the beach",
            "ood_score": 0.22,
            "review_status": "PENDING",
        },
        {
            "review_id": "r3",
            "comment_id": "c3",
            "normalized_en_text": "What is the USD to VND exchange rate today?",
            "original_text": "What is the USD to VND exchange rate today?",
            "ood_score": 0.21,
            "review_status": "PENDING",
        },
        {
            "review_id": "r4",
            "comment_id": "c4",
            "normalized_en_text": "Check the currency exchange rate from USD to VND",
            "original_text": "Check the currency exchange rate from USD to VND",
            "ood_score": 0.19,
            "review_status": "PENDING",
        },
    ]

    tfidf_clusterer = OODClusterer(
        cache_dir=tmp_path / "no-cache",
        prefer_fastembed=False,
    )
    assert tfidf_clusterer.backend == "sklearn_tfidf"
    tfidf_clusters = tfidf_clusterer.cluster_items(items)
    assert len(tfidf_clusters) >= 2
    labels = {c["suggested_label"] for c in tfidf_clusters}
    assert "book_hotel" in labels
    assert "exchange_rate" in labels

    if DEFAULT_FASTEMBED_CACHE.is_dir():
        fast_clusterer = OODClusterer(cache_dir=DEFAULT_FASTEMBED_CACHE, prefer_fastembed=True)
        assert fast_clusterer.backend == "fastembed_local"
        fast_clusters = fast_clusterer.cluster_items(items)
        assert len(fast_clusters) == 2
        assert {c["suggested_label"] for c in fast_clusters} == {"book_hotel", "exchange_rate"}


def test_seed_social_care_demo_populates_db_and_respects_reset(tmp_path: Path) -> None:
    if not DEFAULT_TEST_POOL.is_file():
        pytest.skip("test_pool.jsonl not present")

    db_path = tmp_path / "seed_demo.db"
    result = seed_social_care_demo(
        db_path=db_path,
        test_pool_path=DEFAULT_TEST_POOL,
        limit=120,
        reset=True,
        prefer_fastembed=False,
    )
    assert result["seeded"] is True
    assert result["posts_count"] == 4
    assert result["test_pool_rows"] == 120
    assert result["vietnamese_showcase_rows"] == 10
    assert result["comments_seeded"] == 130
    assert result["tickets_created"] > 0
    assert result["ood_reviews_created"] > 0
    assert result["clusters_formed"] > 0
    assert result["windows_created"] == 1

    store = SocialCareStore(db_path)
    assert store.count_comments() == 130
    assert len(store.list_posts_with_comments(limit_per_post=10)) == 4
    assert len(store.list_tickets()) == result["tickets_created"]
    reviews = store.list_review_items(status="PENDING")
    assert len(reviews) == result["ood_reviews_created"]
    assert all(r["cluster_id"] for r in reviews)

    state = store.get_serving_state()
    assert state is not None
    assert state["active_alias"] == "v6"
    assert state["intent_count"] == 117
    assert get_model_scope_info("v0")["intent_count"] == 90

    # Without --reset, seeding an already-populated DB is a safe no-op.
    second = seed_social_care_demo(
        db_path=db_path,
        test_pool_path=DEFAULT_TEST_POOL,
        limit=120,
        reset=False,
        prefer_fastembed=False,
    )
    assert second["seeded"] is False
    assert second["already_seeded"] is True
    assert json.loads(json.dumps(second))["existing_comments"] == 130


def _seed_tmp_mlflow_v6(mlflow_db: Path, artifact_root: Path) -> str:
    """Create an isolated tmp_path MLflow DB with V5 (@rollback) and V6 (@champion)."""
    from mlflow import MlflowClient
    from mlflow.entities import Metric

    client = MlflowClient(tracking_uri=f"sqlite:///{mlflow_db}")
    exp_id = client.create_experiment(
        "clinc150-continual-qwen3",
        artifact_location=artifact_root.resolve().as_uri(),
    )
    client.create_registered_model("intent-classifier")

    def _add_ver(name: str, status: str) -> str:
        run = client.create_run(experiment_id=exp_id, run_name=name)
        client.log_batch(
            run.info.run_id,
            metrics=[
                Metric("macro_f1", 0.96, 0, 0),
                Metric("old_intent_f1", 0.96, 0, 0),
                Metric("new_intent_f1", 0.97, 0, 0),
                Metric("harmonic_f1", 0.965, 0, 0),
                Metric("ood_auroc", 0.964, 0, 0),
                Metric("ood_fpr95", 0.19, 0, 0),
                Metric("forgetting", 0.0, 0, 0),
                Metric("training_time_sec", 900.0, 0, 0),
            ],
        )
        client.set_terminated(run.info.run_id, "FINISHED")
        mv = client.create_model_version(
            name="intent-classifier",
            source=run.info.artifact_uri,
            run_id=run.info.run_id,
            tags={"status": status, "source_model_version": name},
        )
        return str(mv.version)

    v5_ver = _add_ver("candidate-20260918T011955-1e8985b1", "archived")
    v6_ver = _add_ver("candidate-auto-807e6fe469bb45b3", "champion")
    client.set_registered_model_alias("intent-classifier", "rollback", v5_ver)
    client.set_registered_model_alias("intent-classifier", "champion", v6_ver)
    client.set_registered_model_alias("intent-classifier", "candidate", v6_ver)
    return v6_ver


def test_evidence_loader_loads_24_windows_7_cycles_and_m7_summary(tmp_path: Path) -> None:
    if not (DEFAULT_ARTIFACTS_DIR / "verified-summary.json").is_file():
        pytest.skip("verified full-stream artifact directory not present")

    mlflow_db = tmp_path / "mlflow.db"
    _seed_tmp_mlflow_v6(mlflow_db, tmp_path / "mlartifacts")

    history = load_history_6000(
        artifacts_dir=DEFAULT_ARTIFACTS_DIR,
        tracking_uri=f"sqlite:///{mlflow_db}",
    )
    assert history["summary"]["events_processed"] == 6000
    assert len(history["windows"]) == 24
    assert len(history["cycles"]) == 7
    assert [c["sequence"] for c in history["cycles"]] == [
        1800,
        2542,
        3046,
        3548,
        4295,
        4798,
        5541,
    ]
    assert history["m7_parity_gate"]["decision"] == "NO_GO"
    assert history["m7_parity_gate"]["flipped_sample_id"] == "clinc_test_02365"


@pytest.mark.skipif(not importlib.util.find_spec("mlflow"), reason="MLflow extra not installed")
def test_fastapi_full_social_care_and_live_mlops_loop(tmp_path: Path) -> None:
    from mlflow import MlflowClient

    mlflow_db = tmp_path / "mlflow.db"
    mlartifacts = tmp_path / "mlartifacts"
    v6_ver = _seed_tmp_mlflow_v6(mlflow_db, mlartifacts)
    demo_db = tmp_path / "demo.db"

    engine = SocialCareEngine(
        db_path=demo_db,
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=mlartifacts,
        enable_online_translation=False,
        enable_modal_remote=False,
        prefer_fastembed=False,
    )
    app = create_app(engine=engine, auto_seed_if_empty=False)

    with TestClient(app) as client:
        # 1. Health & Posts
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["mlflow"]["champion_version"] == v6_ver

        posts_resp = client.get("/api/posts")
        assert posts_resp.status_code == 200
        assert len(posts_resp.json()["posts"]) == 4

        # 2. Bilingual comment routing: AUTO_REPLY (VI), URGENT_TICKET (VI), OOD_BLOCK (VI)
        r_auto = client.post(
            "/api/comments",
            json={"text": "Hành lý xách tay được mang mấy kg?", "author_name": "An"},
        )
        assert r_auto.status_code == 200
        d_auto = r_auto.json()
        assert d_auto["comment"]["detected_lang"] == "vi"
        assert d_auto["comment"]["predicted_intent"] == "carry_on"
        assert d_auto["comment"]["action_type"] == "AUTO_REPLY"
        assert d_auto["comment"]["reply_text"]

        r_ticket = client.post(
            "/api/comments",
            json={"text": "Thẻ của tôi vừa bị từ chối thanh toán!", "author_name": "Bình"},
        )
        assert r_ticket.status_code == 200
        d_ticket = r_ticket.json()
        assert d_ticket["comment"]["action_type"] == "URGENT_TICKET"
        ticket_id = d_ticket["ticket"]["ticket_id"]

        tickets_resp = client.get("/api/tickets")
        assert tickets_resp.status_code == 200
        assert any(t["ticket_id"] == ticket_id for t in tickets_resp.json()["tickets"])

        patch_resp = client.patch(
            f"/api/tickets/{ticket_id}",
            json={"status": "RESOLVED", "assigned_note": "Cleared payment limit"},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["ticket"]["status"] == "RESOLVED"

        r_ood = client.post(
            "/api/comments",
            json={"text": "Tôi muốn đặt phòng khách sạn ở Đà Nẵng", "author_name": "Chi"},
        )
        assert r_ood.status_code == 200
        d_ood = r_ood.json()
        assert d_ood["comment"]["is_ood"] == 1
        assert d_ood["comment"]["action_type"] == "OOD_BLOCK"
        assert d_ood["comment"]["reply_text"] is None

        # 3. Compare V0 vs V6 & switch-model
        cmp_resp = client.post(
            "/api/comments/compare",
            json={"text": "Does the restaurant accept reservations tonight?"},
        )
        assert cmp_resp.status_code == 200
        cmp_data = cmp_resp.json()
        assert cmp_data["v0"]["is_ood"] is True
        assert cmp_data["champion"]["is_ood"] is False
        assert cmp_data["champion"]["predicted_intent"] == "accept_reservations"
        assert cmp_data["v0_missed_but_champion_solved"] is True

        sw_v0 = client.post("/api/mlops/switch-model", json={"active_alias": "v0"})
        assert sw_v0.status_code == 200
        assert sw_v0.json()["serving_state"]["intent_count"] == 90
        client.post("/api/mlops/switch-model", json={"active_alias": "v6"})

        # 4. Campaign Burst & CSV Import -> DRIFT_ALERT
        burst_resp = client.post("/api/comments/burst", json={"count": 25})
        assert burst_resp.status_code == 200
        assert burst_resp.json()["processed_count"] == 25
        assert burst_resp.json()["analytics"]["drift_alert"] is True

        csv_content = "text,author\nCan I book a hotel in Tokyo?,CsvUser1\nCheck my order status,CsvUser2\n"
        csv_resp = client.post(
            "/api/comments/import-csv",
            files={"file": ("comments.csv", csv_content.encode("utf-8"), "text/csv")},
        )
        assert csv_resp.status_code == 200
        assert csv_resp.json()["processed_count"] == 2

        # 5. Analytics & OOD Clusters + HITL Review
        analytics_resp = client.get("/api/analytics")
        assert analytics_resp.status_code == 200
        assert analytics_resp.json()["total_comments"] >= 30

        clusters_resp = client.get("/api/ood/clusters")
        assert clusters_resp.status_code == 200
        clusters = clusters_resp.json()["clusters"]
        hotel_cluster = next(c for c in clusters if c["suggested_label"] == "book_hotel")

        review_resp = client.post(
            "/api/ood/review",
            json={
                "cluster_id": hotel_cluster["cluster_id"],
                "confirmed_label": "book_hotel",
                "reviewer_note": "Approved for hotel vertical",
            },
        )
        assert review_resp.status_code == 200
        assert review_resp.json()["updated_count"] >= 1

        # 6. History-6000, Snapshot, Reject G4, Promote Pass & Rollback
        hist_resp = client.get("/api/mlops/history-6000")
        assert hist_resp.status_code == 200
        if (DEFAULT_ARTIFACTS_DIR / "checkpoint" / "monitoring.jsonl").is_file():
            assert len(hist_resp.json()["windows"]) == 24
        else:
            assert isinstance(hist_resp.json()["windows"], list)

        snap_resp = client.post("/api/mlops/cycle/snapshot")
        assert snap_resp.status_code == 200
        snap_data = snap_resp.json()
        assert "book_hotel" in snap_data["new_intents"]
        assert len(snap_data["snapshot_sha256"]) == 64

        rej_resp = client.post(
            "/api/mlops/cycle/run-gate",
            json={"scenario": "reject_g4", "snapshot_sha256": snap_data["snapshot_sha256"]},
        )
        assert rej_resp.status_code == 200
        rej_data = rej_resp.json()
        assert rej_data["accepted"] is False
        assert rej_data["gates"]["G4_ood"]["accepted"] is False
        assert rej_data["serving_state"]["active_alias"] == "v6"

        ml_client = MlflowClient(tracking_uri=f"sqlite:///{mlflow_db}")
        rej_run = ml_client.get_run(rej_data["mlflow_run_id"])
        assert rej_run.data.tags["ingestion_mode"] == "live_continual_pipeline"
        assert rej_run.data.tags["gate_status"] == "REJECTED"
        assert str(ml_client.get_model_version_by_alias("intent-classifier", "champion").version) == v6_ver

        prom_resp = client.post(
            "/api/mlops/cycle/run-gate",
            json={"scenario": "promote_pass", "snapshot_sha256": snap_data["snapshot_sha256"]},
        )
        assert prom_resp.status_code == 200
        prom_data = prom_resp.json()
        assert prom_data["accepted"] is True
        assert prom_data["serving_state"]["active_alias"] == "v7_demo"
        assert "book_hotel" in prom_data["serving_state"]["extra_learned_intents"]

        prom_run = ml_client.get_run(prom_data["mlflow_run_id"])
        assert prom_run.data.tags["ingestion_mode"] == "live_continual_pipeline"
        assert (
            str(ml_client.get_model_version_by_alias("intent-classifier", "champion").version)
            == prom_data["mlflow_model_version"]
        )

        # Behavior on Tab 1 changes immediately after promote!
        r_hotel_after = client.post(
            "/api/comments",
            json={"text": "Tôi muốn đặt phòng khách sạn ở Đà Nẵng"},
        )
        assert r_hotel_after.status_code == 200
        assert r_hotel_after.json()["comment"]["is_ood"] == 0
        assert r_hotel_after.json()["comment"]["predicted_intent"] == "book_hotel"
        assert r_hotel_after.json()["comment"]["action_type"] == "AUTO_REPLY"

        # 7. 1-Click Rollback restores V6 in MLflow & app
        rb_resp = client.post("/api/mlops/rollback")
        assert rb_resp.status_code == 200
        assert rb_resp.json()["serving_state"]["active_alias"] == "v6"
        assert str(ml_client.get_model_version_by_alias("intent-classifier", "champion").version) == v6_ver

        r_hotel_rollback = client.post(
            "/api/comments",
            json={"text": "Tôi muốn đặt phòng khách sạn ở Đà Nẵng"},
        )
        assert r_hotel_rollback.status_code == 200
        assert r_hotel_rollback.json()["comment"]["action_type"] == "OOD_BLOCK"

        # 8. Demo reset restores clean seeded DB & V6 champion
        if DEFAULT_TEST_POOL.is_file():
            reset_resp = client.post("/api/demo/reset")
            assert reset_resp.status_code == 200
            assert reset_resp.json()["reset"] is True
            assert reset_resp.json()["seed"]["comments_seeded"] == 130
            assert str(ml_client.get_model_version_by_alias("intent-classifier", "champion").version) == v6_ver


@pytest.mark.skipif(not importlib.util.find_spec("mlflow"), reason="MLflow extra not installed")
def test_auto_scheduler_zero_click_promotes_and_logs_live_mlflow(tmp_path: Path) -> None:
    from mlflow import MlflowClient

    mlflow_db = tmp_path / "mlflow.db"
    mlartifacts = tmp_path / "mlartifacts"
    _seed_tmp_mlflow_v6(mlflow_db, mlartifacts)

    engine = SocialCareEngine(
        db_path=tmp_path / "demo.db",
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=mlartifacts,
        enable_online_translation=False,
        enable_modal_remote=False,
        prefer_fastembed=False,
        scheduler_interval_seconds=0.1,
        scheduler_min_new_samples=1,
    )
    app = create_app(engine=engine, auto_seed_if_empty=False)

    with TestClient(app) as client:
        sched_on = client.post(
            "/api/mlops/scheduler",
            json={"enabled": True, "interval_seconds": 0.1},
        )
        assert sched_on.status_code == 200
        assert sched_on.json()["enabled"] is True

        client.post("/api/comments", json={"text": "I want to book a hotel in Da Nang"})
        clusters = client.get("/api/ood/clusters").json()["clusters"]
        client.post(
            "/api/ood/review",
            json={"cluster_id": clusters[0]["cluster_id"], "confirmed_label": "book_hotel"},
        )

        deadline = time.monotonic() + 5.0
        promoted_state = None
        while time.monotonic() < deadline:
            state = client.get("/api/health").json()["serving_state"]
            if state["active_alias"] == "v7_demo":
                promoted_state = state
                break
            time.sleep(0.1)

        client.post("/api/mlops/scheduler", json={"enabled": False})
        assert promoted_state is not None
        assert "book_hotel" in promoted_state["extra_learned_intents"]

        ml_client = MlflowClient(tracking_uri=f"sqlite:///{mlflow_db}")
        live_runs = [
            r
            for r in ml_client.search_runs(["1"])
            if r.data.tags.get("ingestion_mode") == "live_continual_pipeline"
        ]
        assert len(live_runs) >= 1
        assert live_runs[0].data.tags["cycle_mode"] == "auto_scheduler"


def test_modal_gateway_integration_and_truthful_fallback(tmp_path: Path) -> None:
    manifest_path = resolve_v6_manifest_path()
    if not manifest_path.is_file():
        pytest.skip("V6 serving_manifest.json not present")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    from intent_mlops.inference.batch import sha256_file

    manifest_sha = sha256_file(manifest_path)

    def fake_ok_invoke(_text: str) -> dict:
        return {
            "model_version": manifest["model_version"],
            "schema_version": manifest["schema_version"],
            "threshold": manifest["threshold"],
            "manifest_sha256": manifest_sha,
            "prediction_source": "live_modal_gpu",
            "known_label": "carry_on",
            "ood_score": 0.032,
            "explicit_oos_score": 0.005,
            "server_latency_ms": 120.5,
            "cold_start": False,
        }

    gateway_ok = ModalPrototypeGateway(manifest_path, invoke=fake_ok_invoke)
    engine_ok = SocialCareEngine(
        db_path=tmp_path / "ok.db",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow_ok.db'}",
        mlflow_artifact_root=tmp_path / "mlartifacts_ok",
        enable_online_translation=False,
        enable_modal_remote=True,
        modal_gateway=gateway_ok,
        prefer_fastembed=False,
    )
    res_ok = engine_ok.process_comment(text="What is the carry-on allowance?")
    assert res_ok["comment"]["inference_source"] == "live_modal_gpu"
    assert res_ok["comment"]["predicted_intent"] == "carry_on"

    def fake_fail_invoke(_text: str) -> dict:
        raise RuntimeError("Modal GPU unreachable")

    gateway_fail = ModalPrototypeGateway(manifest_path, invoke=fake_fail_invoke)
    engine_fail = SocialCareEngine(
        db_path=tmp_path / "fail.db",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow_fail.db'}",
        mlflow_artifact_root=tmp_path / "mlartifacts_fail",
        enable_online_translation=False,
        enable_modal_remote=True,
        modal_gateway=gateway_fail,
        prefer_fastembed=False,
    )
    res_fail = engine_fail.process_comment(text="What is the carry-on allowance?")
    assert res_fail["comment"]["inference_source"] == "local_fallback_calibrated"
    assert res_fail["comment"]["predicted_intent"] == "carry_on"


def test_static_ui_assets_and_demo_csv_import(tmp_path: Path) -> None:
    mlflow_db = tmp_path / "mlflow.db"
    mlartifacts = tmp_path / "mlartifacts"
    _seed_tmp_mlflow_v6(mlflow_db, mlartifacts)
    engine = SocialCareEngine(
        db_path=tmp_path / "demo.db",
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=mlartifacts,
        enable_online_translation=False,
        enable_modal_remote=False,
        prefer_fastembed=False,
    )
    app = create_app(engine=engine, auto_seed_if_empty=False)

    demo_csv = Path(__file__).resolve().parents[1] / "data" / "demo" / "travel_dining_campaign_comments.csv"
    assert demo_csv.is_file()

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "Luma Travel &amp; Dining" in root_resp.text
        assert "/static/app.js" in root_resp.text
        assert "/static/favicon.svg" in root_resp.text

        for asset_path in (
            "/static/favicon.svg",
            "/static/css/tokens.css",
            "/static/styles.css",
            "/static/css/portals.css",
            "/static/app.js",
            "/static/js/icons.js",
            "/static/js/utils.js",
            "/static/js/charts.js",
            "/static/js/portal-customer.js",
            "/static/js/portal-staff.js",
            "/static/js/portal-mlops.js",
        ):
            asset_resp = client.get(asset_path)
            assert asset_resp.status_code == 200, f"Failed loading {asset_path}"

        csv_resp = client.post(
            "/api/comments/import-csv",
            files={"file": (demo_csv.name, demo_csv.read_bytes(), "text/csv")},
        )
        assert csv_resp.status_code == 200
        assert csv_resp.json()["processed_count"] == 30
        assert csv_resp.json()["analytics"]["drift_alert"] is True



def test_three_portal_routes_channel_separation_and_privacy_redirect(tmp_path: Path) -> None:
    mlflow_db = tmp_path / "mlflow.db"
    mlartifacts = tmp_path / "mlartifacts"
    _seed_tmp_mlflow_v6(mlflow_db, mlartifacts)
    db_path = tmp_path / "demo.db"
    seed_social_care_demo(
        db_path=db_path,
        test_pool_path=DEFAULT_TEST_POOL,
        reset=True,
        prefer_fastembed=False,
    )
    engine = SocialCareEngine(
        db_path=db_path,
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=mlartifacts,
        enable_online_translation=False,
        enable_modal_remote=False,
        prefer_fastembed=False,
    )
    app = create_app(engine=engine, auto_seed_if_empty=False)

    with TestClient(app) as client:
        for route in ("/", "/shop", "/staff", "/mlops"):
            resp = client.get(route)
            assert resp.status_code == 200
            assert "/static/app.js" in resp.text

        # Seeded public feed excludes direct private DMs.
        pub_posts = client.get("/api/posts?channel=public_comment").json()["posts"]
        pub_items = [c for p in pub_posts for c in p["comments"]]
        assert pub_items
        assert all(c["channel"] == "public_comment" or c["privacy_redirected"] == 1 for c in pub_items)

        # Minh Khoa has seeded private DMs visible under /api/messages.
        dm_resp = client.get("/api/messages", params={"channel": "private_dm", "author_name": "Minh Khoa"})
        assert dm_resp.status_code == 200
        assert len(dm_resp.json()["messages"]) >= 2

        # Normal public question stays public_comment without privacy redirect.
        r_pub = client.post(
            "/api/comments",
            json={
                "text": "Hành lý xách tay đi Đà Nẵng được mang tối đa mấy kg?",
                "author_name": "Minh Khoa",
                "channel": "public_comment",
            },
        )
        assert r_pub.status_code == 200
        assert r_pub.json()["comment"]["channel"] == "public_comment"
        assert r_pub.json()["comment"]["privacy_redirected"] == 0

        # Private/card complaint accidentally posted on public wall is auto-redirected to private_dm.
        r_priv_pub = client.post(
            "/api/comments",
            json={
                "text": "Thẻ của tôi vừa bị từ chối thanh toán khi đặt vé!",
                "author_name": "Minh Khoa",
                "channel": "public_comment",
            },
        )
        assert r_priv_pub.status_code == 200
        assert r_priv_pub.json()["comment"]["channel"] == "private_dm"
        assert r_priv_pub.json()["comment"]["privacy_redirected"] == 1

        # Analytics exposes channel_breakdown and privacy_redirected_count.
        analytics = client.get("/api/analytics").json()
        assert analytics["channel_breakdown"]["public_comment"] > 0
        assert analytics["channel_breakdown"]["private_dm"] > 0
        assert analytics["privacy_redirected_count"] >= 1


def test_grounded_business_rich_cards_and_v7_hotel_unlock(tmp_path: Path) -> None:
    mlflow_db = tmp_path / "mlflow.db"
    mlartifacts = tmp_path / "mlartifacts"
    _seed_tmp_mlflow_v6(mlflow_db, mlartifacts)
    engine = SocialCareEngine(
        db_path=tmp_path / "demo.db",
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=mlartifacts,
        enable_online_translation=False,
        enable_modal_remote=False,
        prefer_fastembed=False,
    )
    app = create_app(engine=engine, auto_seed_if_empty=False)

    with TestClient(app) as client:
        cat_resp = client.get("/api/catalog")
        assert cat_resp.status_code == 200
        catalog = cat_resp.json()
        assert len(catalog["restaurants"]) >= 3
        assert len(catalog["hotels_unlocked_by_v7"]) >= 2

        # Grounded HCMC budget restaurant query returns real restaurants + local photos.
        r_dine = client.post(
            "/api/comments",
            json={
                "text": "Tôi muốn đặt nhà hàng với giá tốt ở thành phố Hồ Chí Minh",
                "author_name": "Minh Khoa",
                "channel": "public_comment",
            },
        )
        assert r_dine.status_code == 200
        c_dine = r_dine.json()["comment"]
        assert c_dine["action_type"] == "AUTO_REPLY"
        assert c_dine["rich_cards"]
        assert any("/static/images/dining_hcm" in card["image_url"] for card in c_dine["rich_cards"])
        assert any("TP.HCM" in card["badge"] for card in c_dine["rich_cards"])

        # Grounded private DM order lookup returns Minh Khoa's order card.
        r_order = client.post(
            "/api/comments",
            json={
                "text": "Kiểm tra giúp mình trạng thái đơn hàng vừa đặt với.",
                "author_name": "Minh Khoa",
                "channel": "private_dm",
            },
        )
        assert r_order.status_code == 200
        c_order = r_order.json()["comment"]
        assert c_order["rich_cards"]
        assert "LUMA-VN214" in c_order["rich_cards"][0]["title"]

        # Switch to V7-demo (with book_hotel unlocked) -> returns real Da Nang hotel cards.
        client.post("/api/mlops/switch-model", json={"active_alias": "v7_demo"})
        r_hotel = client.post(
            "/api/comments",
            json={
                "text": "Tôi muốn đặt phòng khách sạn gần biển Đà Nẵng",
                "author_name": "Minh Khoa",
                "channel": "public_comment",
            },
        )
        assert r_hotel.status_code == 200
        c_hotel = r_hotel.json()["comment"]
        assert c_hotel["predicted_intent"] == "book_hotel"
        assert c_hotel["action_type"] == "AUTO_REPLY"
        assert len(c_hotel["rich_cards"]) == 2
        assert all("/static/images/hotel_dn" in card["image_url"] for card in c_hotel["rich_cards"])


@pytest.mark.skipif(not importlib.util.find_spec("mlflow"), reason="MLflow extra not installed")
def test_three_layer_privacy_consent_pii_redaction_and_g1_gate(tmp_path: Path) -> None:
    from intent_mlops.social_care.privacy import has_unredacted_pii, redact_pii

    redacted, found = redact_pii("Card 4532-1234-5678-9012, phone 0912345678, email loc@example.com")
    assert "<CARD_NO>" in redacted
    assert "<PHONE>" in redacted
    assert "<EMAIL>" in redacted
    assert {"card_number", "phone", "email"}.issubset(set(found))
    assert has_unredacted_pii(redacted) is False

    mlflow_db = tmp_path / "mlflow.db"
    mlartifacts = tmp_path / "mlartifacts"
    _seed_tmp_mlflow_v6(mlflow_db, mlartifacts)
    engine = SocialCareEngine(
        db_path=tmp_path / "demo.db",
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=mlartifacts,
        enable_online_translation=False,
        enable_modal_remote=False,
        prefer_fastembed=False,
    )
    app = create_app(engine=engine, auto_seed_if_empty=False)

    with TestClient(app) as client:
        # Layer 1: DM with training_consent=False must NOT enter review_items.
        r_optout = client.post(
            "/api/comments",
            json={
                "text": "Can I transfer 500 USD to another bank?",
                "author_name": "Minh Khoa",
                "channel": "private_dm",
                "training_consent": False,
            },
        )
        assert r_optout.status_code == 200
        d_optout = r_optout.json()
        assert d_optout["comment"]["is_ood"] == 1
        assert d_optout["comment"]["training_consent"] == 0
        assert d_optout["review_item"] is None

        # Layer 2: DM with training_consent=True has PII redacted before review_items.
        r_pii = client.post(
            "/api/comments",
            json={
                "text": "Can I transfer 500 USD from card 4532-1234-5678-9012? Call 0912345678",
                "author_name": "Minh Khoa",
                "channel": "private_dm",
                "training_consent": True,
            },
        )
        assert r_pii.status_code == 200
        d_pii = r_pii.json()
        assert d_pii["comment"]["pii_redacted"] == 1
        assert d_pii["review_item"] is not None
        assert "<CARD_NO>" in d_pii["review_item"]["original_text"]
        assert "<PHONE>" in d_pii["review_item"]["original_text"]
        assert "4532-1234-5678-9012" not in d_pii["review_item"]["original_text"]
        assert "0912345678" not in d_pii["review_item"]["original_text"]

        # Layer 3: Confirm redacted item and verify G1_data checks consent & pii_redacted.
        client.post(
            "/api/ood/review",
            json={
                "review_ids": [d_pii["review_item"]["review_id"]],
                "confirmed_label": "transfer",
            },
        )
        gate_resp = client.post(
            "/api/mlops/cycle/run-gate",
            json={"scenario": "promote_pass"},
        )
        assert gate_resp.status_code == 200
        g1 = gate_resp.json()["gates"]["G1_data"]
        assert g1["accepted"] is True
        assert g1["checks"]["consent_verified"] is True
        assert g1["checks"]["pii_redacted"] is True


def test_thesis_four_condition_trigger_policy_and_250_row_pack(tmp_path: Path) -> None:
    if not DEFAULT_TEST_POOL.is_file():
        pytest.skip("test_pool.jsonl not present")

    mlflow_db = tmp_path / "mlflow.db"
    mlartifacts = tmp_path / "mlartifacts"
    _seed_tmp_mlflow_v6(mlflow_db, mlartifacts)
    db_path = tmp_path / "demo.db"
    seed_social_care_demo(
        db_path=db_path,
        test_pool_path=DEFAULT_TEST_POOL,
        reset=True,
        prefer_fastembed=False,
    )
    engine = SocialCareEngine(
        db_path=db_path,
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=mlartifacts,
        enable_online_translation=False,
        enable_modal_remote=False,
        prefer_fastembed=False,
    )
    app = create_app(engine=engine, auto_seed_if_empty=False)

    with TestClient(app) as client:
        # Fresh seeded DB (130 rows, 9 OOD = 6.9% < 8%): all 4 conditions start unmet.
        t0 = client.get("/api/mlops/trigger-status").json()
        assert t0["ready_to_retrain"] is False
        assert t0["conditions"]["window_ready"]["met"] is False
        assert t0["conditions"]["drift_alert"]["met"] is False
        assert t0["conditions"]["min_per_intent"]["met"] is False
        assert t0["conditions"]["min_total_new"]["met"] is False

        # Run official 250-row CLINC test pack -> window_ready & drift_alert turn True.
        pack_resp = client.post("/api/mlops/run-trigger-pack")
        assert pack_resp.status_code == 200
        pack = pack_resp.json()
        assert pack["processed_count"] == 250
        t1 = pack["trigger_status"]
        assert t1["conditions"]["window_ready"]["met"] is True
        assert t1["conditions"]["drift_alert"]["met"] is True
        assert t1["ready_to_retrain"] is False

        # Confirm the top 3 emerging clusters (>= 5 each, >= 20 total) -> 4/4 ready!
        clusters = client.get("/api/ood/clusters").json()["clusters"]
        confirmed_clusters = 0
        for cluster in clusters:
            if cluster["suggested_label"] in {"book_hotel", "exchange_rate", "international_fees"}:
                client.post(
                    "/api/ood/review",
                    json={
                        "cluster_id": cluster["cluster_id"],
                        "confirmed_label": cluster["suggested_label"],
                    },
                )
                confirmed_clusters += 1
        assert confirmed_clusters >= 3

        t2 = client.get("/api/mlops/trigger-status").json()
        assert t2["conditions"]["min_per_intent"]["met"] is True
        assert t2["conditions"]["min_total_new"]["met"] is True
        assert t2["ready_to_retrain"] is True



def test_translator_falls_through_failed_gemini_to_google_gtx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "generativelanguage.googleapis.com" in str(request.url):
            assert "gemini-2.5-flash-lite" in str(request.url)
            return httpx.Response(429, json={"error": "rate limited"})
        if "translate.googleapis.com" in str(request.url):
            return httpx.Response(
                200,
                json=[[["I want to book a hotel room in Da Nang", "Tôi muốn đặt phòng khách sạn ở Đà Nẵng", None, None]]],
            )
        return httpx.Response(500)

    store = SocialCareStore(tmp_path / "tr.db")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    translator = SocialCareTranslator(store=store, enable_online=True, http_client=client)

    res = translator.translate("Tôi muốn đặt phòng khách sạn ở Đà Nẵng")
    assert res.detected_lang == "vi"
    assert res.provider == "google_gtx"
    assert res.normalized_en_text == "I want to book a hotel room in Da Nang"
    assert len(seen_urls) == 2


@pytest.mark.skipif(not importlib.util.find_spec("mlflow"), reason="MLflow extra not installed")
def test_rollback_restores_v5_alias_real_snapshot_files_and_g1_blocks_unredacted_pii(
    tmp_path: Path,
) -> None:
    from mlflow import MlflowClient

    mlflow_db = tmp_path / "mlflow.db"
    mlartifacts = tmp_path / "mlartifacts"
    v6_ver = _seed_tmp_mlflow_v6(mlflow_db, mlartifacts)
    client_ml = MlflowClient(tracking_uri=f"sqlite:///{mlflow_db}")
    initial_rollback = str(
        client_ml.get_model_version_by_alias("intent-classifier", "rollback").version
    )
    assert initial_rollback != v6_ver

    engine = SocialCareEngine(
        db_path=tmp_path / "demo.db",
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=mlartifacts,
        enable_online_translation=False,
        enable_modal_remote=False,
        prefer_fastembed=False,
    )

    r1 = engine.process_comment(text="Can I book a hotel in Da Nang?", author_name="Tester")
    assert r1["review_item"] is not None
    engine.review_ood(
        review_ids=[r1["review_item"]["review_id"]],
        confirmed_label="book_hotel",
    )

    # 1. Real immutable snapshot files materialized on disk
    snap = engine.create_snapshot()
    snap_dir = Path(snap["snapshot_dir"])
    for fname in ("train.jsonl", "replay.jsonl", "label_schema.json", "snapshot_manifest.json"):
        assert (snap_dir / fname).is_file()
    assert snap["leakage_count"] == 0

    # 2. Promote V7 -> Rollback must restore @champion=V6 AND @rollback=V5 (never pointing to itself!)
    prom = engine.run_live_gate(scenario="promote_pass", snapshot_sha256=snap["snapshot_sha256"])
    assert prom["accepted"] is True
    assert set(prom["snapshot_artifacts"]) >= {"train.jsonl", "replay.jsonl", "label_schema.json"}

    rb = engine.rollback_to_v6()
    assert rb["mlflow_champion_version"] == v6_ver
    assert rb["mlflow_rollback_version"] == initial_rollback
    assert (
        str(client_ml.get_model_version_by_alias("intent-classifier", "champion").version)
        == v6_ver
    )
    assert (
        str(client_ml.get_model_version_by_alias("intent-classifier", "rollback").version)
        == initial_rollback
    )

    # 3. G1_data MUST block promotion if unredacted PII slips into confirmed rows!
    with sqlite3.connect(str(tmp_path / "demo.db")) as conn:
        conn.execute(
            "UPDATE review_items SET original_text = 'Call me 0912345678 card 4532-1234-5678-9012' "
            "WHERE review_id = ?",
            (r1["review_item"]["review_id"],),
        )
        conn.commit()
    blocked = engine.run_live_gate(scenario="promote_pass")
    assert blocked["accepted"] is False
    assert blocked["gate_status"] == "REJECTED"
    assert "G1_data" in blocked["failed_gates"]
    assert blocked["gates"]["G1_data"]["accepted"] is False
    assert blocked["serving_state"]["active_alias"] == "v6"


@pytest.mark.skipif(not importlib.util.find_spec("mlflow"), reason="MLflow extra not installed")
def test_v7_demo_dynamically_learns_arbitrary_custom_intent(tmp_path: Path) -> None:
    mlflow_db = tmp_path / "mlflow.db"
    mlartifacts = tmp_path / "mlartifacts"
    _seed_tmp_mlflow_v6(mlflow_db, mlartifacts)
    engine = SocialCareEngine(
        db_path=tmp_path / "demo.db",
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=mlartifacts,
        enable_online_translation=False,
        enable_modal_remote=False,
        prefer_fastembed=False,
    )

    q = "Can I book a private yacht charter in Phu Quoc?"
    before = engine.process_comment(text=q, author_name="Minh Khoa")
    assert before["comment"]["action_type"] == "OOD_BLOCK"
    assert before["review_item"] is not None

    engine.review_ood(
        review_ids=[before["review_item"]["review_id"]],
        confirmed_label="yacht_charter",
    )
    prom = engine.run_live_gate(scenario="promote_pass")
    assert prom["accepted"] is True
    assert "yacht_charter" in prom["serving_state"]["extra_learned_intents"]

    after = engine.process_comment(text="Book private yacht charter Phu Quoc", author_name="Minh Khoa")
    assert after["comment"]["is_ood"] == 0
    assert after["comment"]["predicted_intent"] == "yacht_charter"
    assert after["comment"]["action_type"] == "AUTO_REPLY"


@pytest.mark.skipif(not importlib.util.find_spec("mlflow"), reason="MLflow extra not installed")
def test_staff_reply_persisted_bookings_prometheus_metrics_and_rbac(tmp_path: Path) -> None:
    mlflow_db = tmp_path / "mlflow.db"
    mlartifacts = tmp_path / "mlartifacts"
    _seed_tmp_mlflow_v6(mlflow_db, mlartifacts)
    engine = SocialCareEngine(
        db_path=tmp_path / "demo.db",
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=mlartifacts,
        enable_online_translation=False,
        enable_modal_remote=False,
        prefer_fastembed=False,
    )
    app = create_app(engine=engine, auto_seed_if_empty=False, enforce_rbac=True)

    with TestClient(app) as client:
        # Customer can post comments, create bookings, and check health/metrics without auth
        h = client.get("/api/health").json()
        assert h["rbac"]["enforced"] is True

        cmt = client.post(
            "/api/comments",
            json={"text": "Tôi muốn đặt phòng khách sạn ở Đà Nẵng", "author_name": "Minh Khoa"},
        )
        assert cmt.status_code == 200
        comment_id = cmt.json()["comment"]["comment_id"]

        bk = client.post(
            "/api/bookings",
            json={
                "customer_name": "Minh Khoa",
                "kind": "restaurant",
                "title": "Cục Gạch Quán",
                "price": "320.000đ / người",
            },
        )
        assert bk.status_code == 200
        assert bk.json()["booking"]["booking_id"] == "BK-0001"
        bk_list = client.get("/api/bookings", params={"customer_name": "Minh Khoa"}).json()["bookings"]
        assert len(bk_list) == 1

        # Protected staff & admin endpoints reject unauthenticated requests with 401
        assert client.get("/api/tickets").status_code == 401
        assert client.get("/api/messages").status_code == 401
        assert client.post("/api/mlops/rollback").status_code == 401

        # Login as staff: can read tickets, reply manually, read observability; blocked (403) from admin rollback
        login_staff = client.post(
            "/api/auth/login",
            json={"email": "staff@luma.vn", "password": "luma-staff"},
        )
        assert login_staff.status_code == 200
        assert login_staff.json()["user"]["role"] == "staff"
        assert client.get("/api/tickets").status_code == 200
        assert client.post("/api/mlops/rollback").status_code == 403

        reply = client.post(
            f"/api/messages/{comment_id}/reply",
            json={"reply_text": "Chào Minh Khoa, Luma đã chuyển tư vấn viên hỗ trợ đặt khách sạn!"},
        )
        assert reply.status_code == 200
        assert "tư vấn viên" in reply.json()["message"]["staff_reply_text"]

        obs = client.get("/api/mlops/observability")
        assert obs.status_code == 200
        assert obs.json()["bookings_count"] == 1
        assert obs.json()["total_requests"] == 1

        # Login as mlops_admin: full access including offline runtime switch
        login_admin = client.post(
            "/api/auth/login",
            json={"email": "mlops@luma.vn", "password": "luma-admin"},
        )
        assert login_admin.status_code == 200
        sw = client.post(
            "/api/mlops/switch-model",
            json={"active_alias": "v6", "inference_mode": "local_fallback_only"},
        )
        assert sw.status_code == 200
        assert sw.json()["serving_state"]["inference_mode"] == "local_fallback_only"

        # Prometheus metrics endpoint
        prom_resp = client.get("/metrics")
        assert prom_resp.status_code == 200
        assert "luma_social_care_requests_total 1" in prom_resp.text
        assert "luma_social_care_bookings_total 1" in prom_resp.text


def test_trigger_pack_builder_has_zero_heldout_leakage(tmp_path: Path) -> None:
    from pipelines.build_trigger_test_pack import DEFAULT_RAW_CLINC, build_trigger_250_csv

    if not DEFAULT_RAW_CLINC.is_file():
        pytest.skip("raw CLINC150 data_full.json not present")

    out_csv = tmp_path / "trigger_250.csv"
    report = build_trigger_250_csv(output_csv=out_csv)
    assert report["source_mode"] == "clinc150_raw_train_unused"
    assert report["heldout_overlap_count"] == 0
    assert report["total_rows"] == 250
    assert report["ood_rows"] == 36


def test_gcp_env_overrides_mlflow_ui_url_and_secure_cookies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOCIAL_CARE_MLFLOW_UI_URL", "https://34.124.198.52.sslip.io/mlflow/")
    monkeypatch.setenv("SOCIAL_CARE_SECURE_COOKIES", "1")
    engine = SocialCareEngine(
        db_path=tmp_path / "demo.db",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        mlflow_artifact_root=tmp_path / "mlartifacts",
        enable_modal_remote=False,
        enable_online_translation=False,
        prefer_fastembed=False,
    )
    assert engine.mlflow_ui_url == "https://34.124.198.52.sslip.io/mlflow"
    app = create_app(engine=engine, auto_seed_if_empty=False, enforce_rbac=True)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["mlflow"]["ui_url"] == "https://34.124.198.52.sslip.io/mlflow"
        login = client.post(
            "/api/auth/login",
            json={"email": "mlops@luma.vn", "password": "luma-admin"},
        )
        assert login.status_code == 200
        set_cookie = login.headers.get("set-cookie", "").lower()
        assert "secure" in set_cookie and "httponly" in set_cookie


def test_cancel_reservation_grounds_in_service_kind_and_real_sqlite_bookings(tmp_path: Path) -> None:
    manifest_path = resolve_v6_manifest_path()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    from intent_mlops.inference.batch import sha256_file

    manifest_sha = sha256_file(manifest_path)

    def fake_cancel_invoke(_text: str) -> dict:
        return {
            "model_version": manifest["model_version"],
            "schema_version": manifest["schema_version"],
            "threshold": manifest["threshold"],
            "manifest_sha256": manifest_sha,
            "prediction_source": "live_modal_gpu",
            "known_label": "cancel_reservation",
            "ood_score": 0.11289,
            "explicit_oos_score": 0.01,
            "server_latency_ms": 95.0,
            "cold_start": False,
        }

    engine = SocialCareEngine(
        db_path=tmp_path / "cancel_grounding.db",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        mlflow_artifact_root=tmp_path / "mlartifacts",
        enable_online_translation=False,
        enable_modal_remote=True,
        modal_gateway=ModalPrototypeGateway(manifest_path, invoke=fake_cancel_invoke),
        prefer_fastembed=False,
    )

    # 1) No car booking yet: must NOT mistakenly return restaurant Hải sản Bé Mặn
    no_booking = engine.process_comment(
        text="lúc nãy tôi vừa đặt thuê xe, tôi muốn hủy được không",
        author_name="Minh Khoa",
        channel="private_dm",
    )
    assert no_booking["ticket"]["department"] == "MOBILITY_CAR"
    assert "thuê xe" in (no_booking["comment"]["reply_text"] or "").lower()
    assert "Bé Mặn" not in (no_booking["comment"]["reply_text"] or "")

    # 2) After booking VinFast VF8 Eco in SQLite: cancellation grounds in REAL booking BK-0001
    bk = engine.create_booking(
        customer_name="Minh Khoa",
        kind="car",
        title="VinFast VF8 Eco — Tự lái",
        price="890.000đ / ngày",
    )
    with_booking = engine.process_comment(
        text="lúc nãy tôi vừa đặt thuê xe, tôi muốn hủy được không",
        author_name="Minh Khoa",
        channel="private_dm",
    )
    assert with_booking["ticket"]["department"] == "MOBILITY_CAR"
    assert bk["booking_id"] in (with_booking["comment"]["reply_text"] or "")
    assert "VinFast VF8 Eco" in (with_booking["comment"]["reply_text"] or "")
    assert "Bé Mặn" not in (with_booking["comment"]["reply_text"] or "")
    assert with_booking["comment"]["rich_cards"][0]["kind"] == "car"
    assert bk["booking_id"] in with_booking["comment"]["rich_cards"][0]["title"]

    # 3) Explicit restaurant cancellation still grounds in RES-902 Hải sản Bé Mặn
    dining = engine.process_comment(
        text="Hủy đặt bàn tối nay giúp mình",
        author_name="Minh Khoa",
        channel="private_dm",
    )
    assert dining["ticket"]["department"] == "DINING_RESERVATIONS"
    assert "Bé Mặn" in (dining["comment"]["reply_text"] or "")


def test_unlearned_hotel_near_ood_guardrail_protects_v6_and_unlocks_on_v7(tmp_path: Path) -> None:
    manifest_path = resolve_v6_manifest_path()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    from intent_mlops.inference.batch import sha256_file

    manifest_sha = sha256_file(manifest_path)

    def fake_near_ood_modal(text: str) -> dict:
        lowered = text.lower()
        if "cancel" in lowered:
            label, score = "cancel_reservation", 0.041
        elif "flight" in lowered:
            label, score = "book_flight", 0.01872
        elif "da nang" in lowered and "hotel" in lowered:
            label, score = "restaurant_reservation", 0.11964
        elif "hotel" in lowered and "restaurant" in lowered:
            label, score = "restaurant_suggestion", 0.052
        elif "hotel" in lowered:
            label, score = "book_flight", 0.10769
        else:
            label, score = "book_flight", 0.01872
        return {
            "model_version": manifest["model_version"],
            "schema_version": manifest["schema_version"],
            "threshold": manifest["threshold"],
            "manifest_sha256": manifest_sha,
            "prediction_source": "live_modal_gpu",
            "known_label": label,
            "ood_score": score,
            "explicit_oos_score": 0.0005,
            "server_latency_ms": 92.0,
            "cold_start": False,
        }

    engine = SocialCareEngine(
        db_path=tmp_path / "hotel_guardrail.db",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        mlflow_artifact_root=tmp_path / "mlartifacts",
        enable_online_translation=False,
        enable_modal_remote=True,
        modal_gateway=ModalPrototypeGateway(manifest_path, invoke=fake_near_ood_modal),
        prefer_fastembed=False,
    )

    # 1) Short HCMC hotel query falling near-OOD into book_flight (0.10769 < 0.12086)
    #    must be blocked safely as OOD on V6 and queued for HITL review — never flight cards!
    hcm_hotel = engine.process_comment(
        text="tôi muốn đặt khách sạn ở thành phố Hồ Chí Minh",
        author_name="Minh Khoa",
        channel="public_comment",
    )
    assert hcm_hotel["comment"]["inference_source"] == "live_modal_gpu"
    assert hcm_hotel["comment"]["ood_score"] == pytest.approx(0.10769, abs=1e-5)
    assert hcm_hotel["comment"]["is_ood"] == 1
    assert hcm_hotel["comment"]["predicted_intent"] == "oos"
    assert hcm_hotel["comment"]["action_type"] == "OOD_BLOCK"
    assert hcm_hotel["comment"]["rich_cards"] == []
    assert hcm_hotel["review_item"] is not None

    # 2) Near-OOD hotel query misrouted to restaurant_reservation on V6 must also OOD-block.
    dn_hotel = engine.process_comment(
        text="I want to book a hotel room near Da Nang beach",
        author_name="Minh Khoa",
        channel="public_comment",
    )
    assert dn_hotel["comment"]["is_ood"] == 1
    assert dn_hotel["comment"]["action_type"] == "OOD_BLOCK"
    assert dn_hotel["comment"]["rich_cards"] == []

    # 3) Non-regression: real flights, flight+hotel combo, hotel-restaurant, and hotel cancel still work.
    real_flight = engine.process_comment(
        text="Tôi muốn đặt vé máy bay đi Đà Nẵng",
        author_name="Minh Khoa",
        channel="public_comment",
    )
    assert real_flight["comment"]["is_ood"] == 0
    assert real_flight["comment"]["predicted_intent"] == "book_flight"
    assert real_flight["comment"]["action_type"] == "AUTO_REPLY"

    combo_flight = engine.process_comment(
        text="I want to book a flight and hotel in Da Nang",
        author_name="Minh Khoa",
        channel="public_comment",
    )
    assert combo_flight["comment"]["is_ood"] == 0
    assert combo_flight["comment"]["predicted_intent"] == "book_flight"

    hotel_dining = engine.process_comment(
        text="Can you recommend a restaurant inside the hotel in District 1?",
        author_name="Minh Khoa",
        channel="public_comment",
    )
    assert hotel_dining["comment"]["is_ood"] == 0
    assert hotel_dining["comment"]["predicted_intent"] == "restaurant_suggestion"

    hotel_cancel = engine.process_comment(
        text="Hủy đặt phòng khách sạn giúp mình",
        author_name="Minh Khoa",
        channel="private_dm",
    )
    assert hotel_cancel["comment"]["is_ood"] == 0
    assert hotel_cancel["comment"]["predicted_intent"] == "cancel_reservation"
    assert hotel_cancel["ticket"]["department"] == "HOSPITALITY"

    # 4) Once V7-demo unlocks book_hotel, both the updated preset and HCMC hotel query unlock hotel cards!
    engine.switch_model(active_alias="v7_demo")
    preset_v7 = engine.process_comment(
        text="Tìm giúp mình phòng khách sạn có đánh giá tốt gần biển Đà Nẵng",
        author_name="Minh Khoa",
        channel="public_comment",
    )
    assert preset_v7["comment"]["is_ood"] == 0
    assert preset_v7["comment"]["predicted_intent"] == "book_hotel"
    assert preset_v7["comment"]["action_type"] == "AUTO_REPLY"
    assert len(preset_v7["comment"]["rich_cards"]) == 2

    hcm_v7 = engine.process_comment(
        text="tôi muốn đặt khách sạn ở thành phố Hồ Chí Minh",
        author_name="Minh Khoa",
        channel="public_comment",
    )
    assert hcm_v7["comment"]["is_ood"] == 0
    assert hcm_v7["comment"]["predicted_intent"] == "book_hotel"
    assert hcm_v7["comment"]["action_type"] == "AUTO_REPLY"


@pytest.mark.skipif(not importlib.util.find_spec("mlflow"), reason="MLflow extra not installed")
def test_mlflow_added_training_data_per_item_review_and_champion_notifications(tmp_path: Path) -> None:
    from mlflow import MlflowClient

    mlflow_db = tmp_path / "mlflow.db"
    mlartifacts = tmp_path / "mlartifacts"
    v6_ver = _seed_tmp_mlflow_v6(mlflow_db, mlartifacts)
    engine = SocialCareEngine(
        db_path=tmp_path / "demo.db",
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=mlartifacts,
        enable_online_translation=False,
        enable_modal_remote=False,
        prefer_fastembed=False,
    )
    app = create_app(engine=engine, auto_seed_if_empty=False)

    with TestClient(app) as client:
        # 1) Create two OOD items that cluster together + one bad/noisy sentence in same cluster
        r1 = client.post("/api/comments", json={"text": "Book a beachfront hotel room in Da Nang", "author_name": "A"}).json()
        r2 = client.post("/api/comments", json={"text": "Reserve a hotel room near My Khe beach", "author_name": "B"}).json()
        r3 = client.post("/api/comments", json={"text": "Free bitcoin hotel airdrop spam link", "author_name": "C"}).json()
        rid1 = r1["review_item"]["review_id"]
        rid2 = r2["review_item"]["review_id"]
        rid3 = r3["review_item"]["review_id"]

        # Item-by-item review: confirm rid1 & rid2 individually, dismiss rid3 individually, then test undo (PENDING) & re-dismiss
        rev1 = client.post(
            "/api/ood/review",
            json={"review_ids": [rid1], "confirmed_label": "book_hotel", "review_status": "CONFIRMED"},
        )
        assert rev1.status_code == 200
        assert rev1.json()["updated_count"] == 1
        assert "trigger_status" in rev1.json()

        rev2 = client.post(
            "/api/ood/review",
            json={"review_ids": [rid2], "confirmed_label": "book_hotel", "review_status": "CONFIRMED"},
        )
        assert rev2.status_code == 200

        rev3 = client.post(
            "/api/ood/review",
            json={"review_ids": [rid3], "confirmed_label": "oos_dismissed", "review_status": "DISMISSED"},
        )
        assert rev3.status_code == 200

        # Undo rid3 -> PENDING, then dismiss again
        undo3 = client.post(
            "/api/ood/review",
            json={"review_ids": [rid3], "confirmed_label": "", "review_status": "PENDING"},
        )
        assert undo3.status_code == 200
        assert engine.store.get_confirmed_intent_counts() == {"book_hotel": 2}
        client.post(
            "/api/ood/review",
            json={"review_ids": [rid3], "confirmed_label": "oos_dismissed", "review_status": "DISMISSED"},
        )

        # 2) Run G4 Reject -> Champion UNCHANGED notification + retrain progress recorded
        rej = client.post("/api/mlops/cycle/run-gate", json={"scenario": "reject_g4"}).json()
        assert rej["accepted"] is False
        assert rej["champion_changed"] is False
        assert rej["notification"]["event_type"] == "CHAMPION_UNCHANGED"
        assert rej["notification"]["champion_changed"] is False

        notif_after_rej = client.get("/api/mlops/notifications").json()
        assert notif_after_rej["retrain_progress"]["status"] == "completed"
        assert notif_after_rej["retrain_progress"]["champion_changed"] is False
        assert notif_after_rej["latest_champion_event"]["event_type"] == "CHAMPION_UNCHANGED"
        assert any(n["event_type"] == "RETRAIN_STARTED" for n in notif_after_rej["notifications"])

        # 3) Run Promote Pass -> Champion CHANGED notification + MLflow Dataset Input + CSV artifact logged
        prom = client.post("/api/mlops/cycle/run-gate", json={"scenario": "promote_pass"}).json()
        assert prom["accepted"] is True
        assert prom["champion_changed"] is True
        assert prom["notification"]["event_type"] == "CHAMPION_PROMOTED"
        assert prom["notification"]["champion_changed"] is True
        prom_ver = prom["mlflow_model_version"]
        prom_run_id = prom["mlflow_run_id"]

        ml_client = MlflowClient(tracking_uri=f"sqlite:///{mlflow_db}")
        run_obj = ml_client.get_run(prom_run_id)
        assert len(run_obj.inputs.dataset_inputs) >= 1
        assert run_obj.data.tags["added_sample_count"] == "2"
        assert "book_hotel" in run_obj.data.tags["added_intents"]
        art_paths = {a.path for a in ml_client.list_artifacts(prom_run_id, "training_data")}
        assert "training_data/added_training_data.csv" in art_paths
        assert "training_data/added_training_data.jsonl" in art_paths
        assert "training_data/added_data_summary.json" in art_paths

        # 4) Verify /api/mlops/versions and /api/mlops/versions/{ver}/training-data return exact added rows (excluding dismissed spam!)
        vers = client.get("/api/mlops/versions").json()["versions"]
        prom_entry = next(v for v in vers if v["version"] == prom_ver)
        assert prom_entry["is_champion"] is True
        assert prom_entry["added_sample_count"] == 2
        assert "book_hotel" in prom_entry["added_intents"]

        td = client.get(f"/api/mlops/versions/{prom_ver}/training-data").json()
        assert td["version"] == prom_ver
        assert td["added_sample_count"] == 2
        texts = [r["text"] for r in td["rows"]]
        assert any("beachfront hotel" in t.lower() for t in texts)
        assert any("my khe beach" in t.lower() for t in texts)
        assert not any("bitcoin" in t.lower() for t in texts)

        # 5) Rollback records CHAMPION_ROLLBACK notification
        rb = client.post("/api/mlops/rollback").json()
        assert rb["champion_changed"] is True
        assert rb["mlflow_champion_version"] == v6_ver
        notif_after_rb = client.get("/api/mlops/notifications").json()
        assert notif_after_rb["latest_champion_event"]["event_type"] == "CHAMPION_ROLLBACK"


@pytest.mark.skipif(not importlib.util.find_spec("mlflow"), reason="MLflow extra not installed")
def test_multi_staff_reviewer_identity_timestamp_and_mlflow_lineage(tmp_path: Path) -> None:
    import csv

    from mlflow import MlflowClient

    mlflow_db = tmp_path / "mlflow.db"
    mlartifacts = tmp_path / "mlartifacts"
    _seed_tmp_mlflow_v6(mlflow_db, mlartifacts)
    engine = SocialCareEngine(
        db_path=tmp_path / "demo_multi_staff.db",
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=mlartifacts,
        enable_online_translation=False,
        enable_modal_remote=False,
        prefer_fastembed=False,
    )
    app = create_app(engine=engine, auto_seed_if_empty=False, enforce_rbac=True)

    with TestClient(app) as client:
        # Customer posts 3 OOD utterances
        r1 = client.post("/api/comments", json={"text": "Book a beachfront hotel room in Da Nang", "author_name": "A"}).json()
        r2 = client.post("/api/comments", json={"text": "Reserve a 5-star resort hotel near Phu Quoc", "author_name": "B"}).json()
        r3 = client.post("/api/comments", json={"text": "Free crypto token hotel giveaway spam", "author_name": "C"}).json()
        rid1 = r1["review_item"]["review_id"]
        rid2 = r2["review_item"]["review_id"]
        rid3 = r3["review_item"]["review_id"]

        # Staff #1 logs in and approves rid1
        login1 = client.post("/api/auth/login", json={"email": "staff@luma.vn", "password": "luma-staff"})
        assert login1.status_code == 200
        staff1_name = login1.json()["user"]["name"]
        rev1 = client.post(
            "/api/ood/review",
            json={"review_ids": [rid1], "confirmed_label": "book_hotel", "review_status": "CONFIRMED"},
        )
        assert rev1.status_code == 200

        # Staff #2 logs in and approves rid2 + dismisses rid3
        login2 = client.post("/api/auth/login", json={"email": "staff2@luma.vn", "password": "luma-staff"})
        assert login2.status_code == 200
        staff2_name = login2.json()["user"]["name"]
        assert staff2_name != staff1_name

        rev2 = client.post(
            "/api/ood/review",
            json={"review_ids": [rid2], "confirmed_label": "book_hotel", "review_status": "CONFIRMED"},
        )
        assert rev2.status_code == 200
        rev3 = client.post(
            "/api/ood/review",
            json={"review_ids": [rid3], "confirmed_label": "oos_dismissed", "review_status": "DISMISSED"},
        )
        assert rev3.status_code == 200

        clusters_payload = client.get("/api/ood/clusters").json()
        all_items = {
            it["review_id"]: it
            for c in clusters_payload["clusters"]
            for it in c["items"]
        }
        assert all_items[rid1]["reviewed_by"] == staff1_name
        assert all_items[rid1]["reviewed_by_email"] == "staff@luma.vn"
        assert all_items[rid1]["reviewed_at"]

        assert all_items[rid2]["reviewed_by"] == staff2_name
        assert all_items[rid2]["reviewed_by_email"] == "staff2@luma.vn"
        assert all_items[rid2]["reviewed_at"]

        assert all_items[rid3]["reviewed_by"] == staff2_name
        assert all_items[rid3]["reviewed_by_email"] == "staff2@luma.vn"
        assert all_items[rid3]["reviewed_at"]

        reviewer_emails = {r["reviewed_by_email"] for r in clusters_payload["reviewer_stats"]}
        assert reviewer_emails == {"staff@luma.vn", "staff2@luma.vn"}

        # Undo rid3 -> PENDING clears reviewer identity and timestamp
        undo3 = client.post(
            "/api/ood/review",
            json={"review_ids": [rid3], "confirmed_label": "", "review_status": "PENDING"},
        )
        assert undo3.status_code == 200
        all_items_after_undo = {
            it["review_id"]: it
            for c in undo3.json()["clusters"]
            for it in c["items"]
        }
        assert all_items_after_undo[rid3]["reviewed_by"] is None
        assert all_items_after_undo[rid3]["reviewed_by_email"] is None
        assert all_items_after_undo[rid3]["reviewed_at"] is None

        # MLOps Admin runs promote_pass -> reviewer provenance persists into MLflow & /api/mlops/versions
        login_admin = client.post("/api/auth/login", json={"email": "mlops@luma.vn", "password": "luma-admin"})
        assert login_admin.status_code == 200

        prom = client.post("/api/mlops/cycle/run-gate", json={"scenario": "promote_pass"}).json()
        assert prom["accepted"] is True
        prom_ver = prom["mlflow_model_version"]
        prom_run_id = prom["mlflow_run_id"]
        assert {r["reviewed_by_email"] for r in prom["reviewers"]} == {"staff@luma.vn", "staff2@luma.vn"}
        assert staff1_name in prom["notification"]["message"]
        assert staff2_name in prom["notification"]["message"]

        # Verify MLflow versions list exposes reviewer summary & count
        vers = client.get("/api/mlops/versions").json()["versions"]
        v_entry = next(v for v in vers if v["version"] == prom_ver)
        assert v_entry["reviewer_count"] == 2
        assert "staff@luma.vn" in v_entry["reviewers_summary"]
        assert "staff2@luma.vn" in v_entry["reviewers_summary"]

        # Verify /api/mlops/versions/{ver}/training-data preserves exact per-row reviewer & timestamp
        td = client.get(f"/api/mlops/versions/{prom_ver}/training-data").json()
        assert len(td["reviewers"]) == 2
        rows_by_id = {r["sample_id"]: r for r in td["rows"]}
        assert rows_by_id[rid1]["reviewed_by"] == staff1_name
        assert rows_by_id[rid1]["reviewed_by_email"] == "staff@luma.vn"
        assert rows_by_id[rid1]["reviewed_at"] == all_items[rid1]["reviewed_at"]
        assert rows_by_id[rid2]["reviewed_by"] == staff2_name
        assert rows_by_id[rid2]["reviewed_by_email"] == "staff2@luma.vn"
        assert rows_by_id[rid2]["reviewed_at"] == all_items[rid2]["reviewed_at"]

        # Verify MLflow CSV artifact itself carries reviewed_by, reviewed_by_email, reviewed_at columns
        ml_client = MlflowClient(tracking_uri=f"sqlite:///{mlflow_db}")
        csv_dl = ml_client.download_artifacts(prom_run_id, "training_data/added_training_data.csv", str(tmp_path))
        with open(csv_dl, encoding="utf-8", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))
        assert len(csv_rows) == 2
        assert {r["reviewed_by_email"] for r in csv_rows} == {"staff@luma.vn", "staff2@luma.vn"}
        assert all(r["reviewed_at"] for r in csv_rows)



