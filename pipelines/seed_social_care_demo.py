from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from intent_mlops.social_care.catalog import (
    DEFAULT_V6_OOD_THRESHOLD,
    DEMO_POSTS,
    decide_comment_action,
    default_channel_for_intent,
    get_intent_domain,
    get_model_scope_info,
    route_post_for_intent,
)
from intent_mlops.social_care.clustering import OODClusterer
from intent_mlops.social_care.knowledge_base import enrich_reply_with_business_data
from intent_mlops.social_care.privacy import redact_pii
from intent_mlops.social_care.store import DEFAULT_SOCIAL_CARE_DB, SocialCareStore
from intent_mlops.social_care.translator import SocialCareTranslator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST_POOL = (
    PROJECT_ROOT / "data" / "processed" / "clinc_cgid_90_20_20_20_v1" / "test_pool.jsonl"
)

ALLOWED_TEST_POOL_DOMAINS: frozenset[str] = frozenset(
    {
        "travel",
        "kitchen_and_dining",
        "credit_cards",
        "banking",
        "home",
        "small_talk",
        "out_of_scope",
    }
)

EXCLUDED_TEST_POOL_LABELS: frozenset[str] = frozenset({"translate"})

KNOWN_PRIORITY_INTENTS: tuple[str, ...] = (
    # Travel
    "book_flight",
    "flight_status",
    "carry_on",
    "car_rental",
    "lost_luggage",
    "travel_alert",
    "international_visa",
    "travel_suggestion",
    # Dining
    "accept_reservations",
    "restaurant_reservation",
    "restaurant_reviews",
    "cancel_reservation",
    "restaurant_suggestion",
    "how_busy",
    "nutrition_info",
    # Cards, Banking & Orders
    "order_status",
    "order",
    "card_declined",
    "damaged_card",
    "report_lost_card",
    "report_fraud",
    "freeze_account",
    "rewards_balance",
    "redeem_rewards",
    "apr",
    "balance",
    "bill_balance",
    "transactions",
    "application_status",
    # Small talk
    "greeting",
    "thank_you",
    "what_can_i_ask_you",
)

# Keep seeded baseline OOD rate < 8% (9 / 130 = 6.9% including 4 Vietnamese showcase OOD rows)
# so the demo starts STABLE and the official 250-row test pack visibly triggers DRIFT_ALERT (>= 8%).
SEED_OOD_QUOTAS: tuple[tuple[str, int], ...] = (
    ("book_hotel", 2),
    ("exchange_rate", 2),
    ("international_fees", 1),
)

PRIORITY_INTENTS: tuple[str, ...] = KNOWN_PRIORITY_INTENTS + tuple(
    label for label, _ in SEED_OOD_QUOTAS
)

VIETNAMESE_SHOWCASE_COMMENTS: tuple[dict[str, str], ...] = (
    {
        "sample_id": "vietnamese_showcase_01",
        "author_name": "Minh Anh",
        "text": "Hành lý xách tay đi Đà Nẵng được mang tối đa mấy kg vậy shop?",
        "expected_label": "carry_on",
    },
    {
        "sample_id": "vietnamese_showcase_02",
        "author_name": "Hoàng Nam",
        "text": "Nhà hàng có nhận đặt bàn tối nay cho 4 người không?",
        "expected_label": "accept_reservations",
    },
    {
        "sample_id": "vietnamese_showcase_03",
        "author_name": "Minh Khoa",
        "text": "Thẻ của tôi vừa bị từ chối thanh toán khi đặt vé!",
        "expected_label": "card_declined",
    },
    {
        "sample_id": "vietnamese_showcase_04",
        "author_name": "Minh Khoa",
        "text": "Kiểm tra giúp mình trạng thái đơn hàng vé máy bay vừa đặt với.",
        "expected_label": "order_status",
    },
    {
        "sample_id": "vietnamese_showcase_05",
        "author_name": "Ngọc Hân",
        "text": "Mình bị mất hành lý ở sân bay Nội Bài, cần hỗ trợ gấp!",
        "expected_label": "lost_luggage",
    },
    {
        "sample_id": "vietnamese_showcase_06",
        "author_name": "Đức Mạnh",
        "text": "Cho mình hủy đặt bàn tối nay ở nhà hàng biển nhé.",
        "expected_label": "cancel_reservation",
    },
    {
        "sample_id": "vietnamese_showcase_07",
        "author_name": "Lan Phương",
        "text": "Tôi muốn đặt phòng khách sạn gần biển Đà Nẵng cuối tuần này.",
        "expected_label": "book_hotel",
    },
    {
        "sample_id": "vietnamese_showcase_08",
        "author_name": "Tuấn Kiệt",
        "text": "Bên mình có hỗ trợ đặt phòng khách sạn ở trung tâm Tokyo không?",
        "expected_label": "book_hotel",
    },
    {
        "sample_id": "vietnamese_showcase_09",
        "author_name": "Gia Huy",
        "text": "Phí giao dịch quốc tế khi quẹt thẻ ở Nhật là bao nhiêu phần trăm?",
        "expected_label": "international_fees",
    },
    {
        "sample_id": "vietnamese_showcase_10",
        "author_name": "Khánh Linh",
        "text": "Mua bán bitcoin nhận thưởng airdrop ngay hôm nay!",
        "expected_label": "oos",
    },
)

DEMO_AUTHORS: tuple[str, ...] = (
    "Alex Nguyen",
    "Sophia Tran",
    "Daniel Le",
    "Emily Pham",
    "Liam Hoang",
    "Chloe Vo",
    "Marcus Bui",
    "Hannah Do",
)


def _deterministic_ood_score(text: str, is_ood: bool, threshold: float) -> float:
    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    unit = (digest % 1000) / 1000.0
    if is_ood:
        return round(threshold + 0.045 + unit * 0.125, 5)
    return round(0.018 + unit * max(0.02, threshold - 0.05), 5)


def _select_test_pool_rows(test_pool_path: Path, limit: int) -> list[dict[str, Any]]:
    if not test_pool_path.is_file():
        raise FileNotFoundError(f"test_pool.jsonl not found: {test_pool_path}")

    by_label: dict[str, list[dict[str, Any]]] = {}
    with test_pool_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            domain = str(row.get("domain", ""))
            label = str(row.get("label", ""))
            if domain not in ALLOWED_TEST_POOL_DOMAINS:
                continue
            if label in EXCLUDED_TEST_POOL_LABELS:
                continue
            if domain == "home" and label not in {"order", "order_status"}:
                continue
            by_label.setdefault(label, []).append(row)

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # Pass 1: exact small OOD baseline quota so seeded DB stays STABLE (<8% OOD) yet has starter clusters.
    for label, quota in SEED_OOD_QUOTAS:
        for row in by_label.get(label, [])[:quota]:
            if len(selected) >= limit:
                break
            sid = str(row["sample_id"])
            if sid not in seen_ids:
                seen_ids.add(sid)
                selected.append(row)

    # Pass 2: select known commercial intents in balanced round-robin.
    for round_idx in range(6):
        for label in KNOWN_PRIORITY_INTENTS:
            if len(selected) >= limit:
                break
            candidates = by_label.get(label, [])
            if round_idx < len(candidates):
                row = candidates[round_idx]
                sid = str(row["sample_id"])
                if sid not in seen_ids:
                    seen_ids.add(sid)
                    selected.append(row)

    # Pass 3: fill any remaining slots from known allowed domains deterministically.
    if len(selected) < limit:
        known_set = set(KNOWN_PRIORITY_INTENTS)
        for label in sorted(by_label):
            if label not in known_set:
                continue
            for row in by_label[label]:
                if len(selected) >= limit:
                    break
                sid = str(row["sample_id"])
                if sid not in seen_ids:
                    seen_ids.add(sid)
                    selected.append(row)
            if len(selected) >= limit:
                break

    return selected[:limit]


def seed_social_care_demo(
    *,
    db_path: Path = DEFAULT_SOCIAL_CARE_DB,
    test_pool_path: Path = DEFAULT_TEST_POOL,
    limit: int = 120,
    reset: bool = False,
    prefer_fastembed: bool = True,
) -> dict[str, Any]:
    store = SocialCareStore(db_path=db_path)
    if reset:
        store.reset_demo_data()
    elif store.count_comments() > 0:
        return {
            "seeded": False,
            "already_seeded": True,
            "db_path": str(store.db_path),
            "existing_comments": store.count_comments(),
        }

    for post in DEMO_POSTS:
        store.upsert_post(post)

    scope = get_model_scope_info("v6")
    v6_intents = scope["intents"]
    ood_threshold = float(scope["ood_threshold"] or DEFAULT_V6_OOD_THRESHOLD)
    model_version = str(scope["model_version"])
    schema_version = str(scope["schema_version"])

    translator = SocialCareTranslator(store=store, enable_online=False)
    pool_rows = _select_test_pool_rows(test_pool_path, limit=limit)

    base_time = datetime(2026, 12, 1, 9, 0, 0, tzinfo=UTC)
    raw_items: list[dict[str, Any]] = [
        {
            "sample_id": str(row["sample_id"]),
            "author_name": DEMO_AUTHORS[idx % len(DEMO_AUTHORS)],
            "text": str(row["text"]),
            "expected_label": str(row["label"]),
            "expected_domain": str(row["domain"]),
            "source_channel": "seed_test_pool",
        }
        for idx, row in enumerate(pool_rows)
    ]
    for vi_item in VIETNAMESE_SHOWCASE_COMMENTS:
        raw_items.append(
            {
                "sample_id": vi_item["sample_id"],
                "author_name": vi_item["author_name"],
                "text": vi_item["text"],
                "expected_label": vi_item["expected_label"],
                "expected_domain": get_intent_domain(vi_item["expected_label"]),
                "source_channel": "seed_test_pool",
            }
        )

    # Spread OOD and in-scope items evenly so the final seeded window starts STABLE (<20% OOD),
    # allowing Campaign Burst / CSV Import in the live demo to trigger DRIFT_ALERT visibly.
    in_scope_items = [
        it for it in raw_items if it["expected_label"] != "oos" and it["expected_label"] in v6_intents
    ]
    ood_items_pool = [
        it for it in raw_items if it["expected_label"] == "oos" or it["expected_label"] not in v6_intents
    ]
    combined_items: list[dict[str, Any]] = []
    # Keep only 2 OOD items inside the final tail window (~25 items) and place the rest earlier.
    tail_ood = ood_items_pool[-2:] if len(ood_items_pool) >= 2 else ood_items_pool
    early_ood = ood_items_pool[:-2] if len(ood_items_pool) >= 2 else []
    early_in_scope = in_scope_items[:-23] if len(in_scope_items) > 23 else []
    tail_in_scope = in_scope_items[-23:] if len(in_scope_items) > 23 else in_scope_items

    early_step = max(1, len(early_in_scope) // max(1, len(early_ood)))
    ood_idx = 0
    for idx, item in enumerate(early_in_scope):
        combined_items.append(item)
        if ood_idx < len(early_ood) and (idx + 1) % early_step == 0:
            combined_items.append(early_ood[ood_idx])
            ood_idx += 1
    while ood_idx < len(early_ood):
        combined_items.append(early_ood[ood_idx])
        ood_idx += 1

    # Interleave tail items (23 in-scope + 2 OOD => 8% OOD in final seeded window)
    for idx, item in enumerate(tail_in_scope):
        combined_items.append(item)
        if idx in {7, 17} and tail_ood:
            combined_items.append(tail_ood.pop(0))
    combined_items.extend(tail_ood)

    inserted_comments: list[dict[str, Any]] = []
    tickets_created = 0
    ood_items_for_clustering: list[dict[str, Any]] = []

    for idx, item in enumerate(combined_items):
        created_at = (base_time + timedelta(minutes=idx * 3)).isoformat()
        tr = translator.translate(item["text"])
        true_label = item["expected_label"]
        is_ood = true_label == "oos" or true_label not in v6_intents
        predicted_intent = "oos" if is_ood else true_label
        predicted_domain = (
            "out_of_scope" if is_ood else get_intent_domain(predicted_intent)
        )
        ood_score = _deterministic_ood_score(tr.normalized_en_text, is_ood, ood_threshold)
        post_id = route_post_for_intent(true_label, item["expected_domain"])

        decision = decide_comment_action(
            predicted_intent=predicted_intent,
            predicted_domain=predicted_domain,
            is_ood=is_ood,
            detected_lang=tr.detected_lang,
            original_text=tr.original_text,
        )

        comment_id = f"cmt-seed-{idx + 1:04d}"
        channel = default_channel_for_intent(true_label)
        enriched_reply, rich_cards = enrich_reply_with_business_data(
            predicted_intent=predicted_intent,
            detected_lang=tr.detected_lang,
            original_text=tr.original_text,
            normalized_en_text=tr.normalized_en_text,
            author_name=item["author_name"],
            channel=channel,
            is_ood=is_ood,
            base_reply_text=decision.reply_text,
            action_type=decision.action_type,
        )
        redacted_orig, pii_orig_types = redact_pii(tr.original_text)
        redacted_en, pii_en_types = redact_pii(tr.normalized_en_text)
        pii_found = bool(pii_orig_types or pii_en_types)

        ticket_id: str | None = None
        if decision.action_type == "URGENT_TICKET":
            ticket_id = store.next_ticket_id()

        comment = store.insert_comment(
            {
                "comment_id": comment_id,
                "post_id": post_id,
                "author_name": item["author_name"],
                "source_channel": item["source_channel"],
                "channel": channel,
                "privacy_redirected": 0,
                "training_consent": 1,
                "pii_redacted": 1 if pii_found else 0,
                "rich_cards": rich_cards,
                "source_sample_id": item["sample_id"],
                "original_text": tr.original_text,
                "detected_lang": tr.detected_lang,
                "normalized_en_text": tr.normalized_en_text,
                "translation_provider": tr.provider,
                "model_version": model_version,
                "inference_source": "local_fallback_calibrated",
                "predicted_intent": predicted_intent,
                "predicted_domain": predicted_domain,
                "ood_score": ood_score,
                "ood_threshold": ood_threshold,
                "is_ood": 1 if is_ood else 0,
                "action_type": decision.action_type,
                "reply_text": enriched_reply,
                "ticket_id": ticket_id,
                "latency_ms": 12.0 + (idx % 7) * 1.5,
                "cold_start": 0,
                "created_at": created_at,
            }
        )
        inserted_comments.append(comment)

        if ticket_id is not None:
            store.insert_ticket(
                {
                    "ticket_id": ticket_id,
                    "comment_id": comment_id,
                    "department": decision.ticket_department or "PAYMENT_CARDS",
                    "priority": decision.ticket_priority or "URGENT",
                    "status": "OPEN",
                    "predicted_intent": predicted_intent,
                    "summary": decision.ticket_summary or tr.original_text[:140],
                    "created_at": created_at,
                    "updated_at": created_at,
                }
            )
            tickets_created += 1

        if decision.action_type == "OOD_BLOCK":
            review_record = store.insert_review_item(
                {
                    "review_id": f"rev-seed-{idx + 1:04d}",
                    "comment_id": comment_id,
                    "cluster_id": None,
                    "normalized_en_text": redacted_en,
                    "original_text": redacted_orig,
                    "ood_score": ood_score,
                    "review_status": "PENDING",
                }
            )
            ood_items_for_clustering.append(review_record)

    clusterer = OODClusterer(prefer_fastembed=prefer_fastembed)
    clusters = clusterer.cluster_items(ood_items_for_clustering)
    cluster_mapping: dict[str, str] = {}
    for cluster in clusters:
        for review_id in cluster["review_ids"]:
            cluster_mapping[review_id] = cluster["cluster_id"]
    store.update_review_cluster_assignments(cluster_mapping)

    # Thesis-aligned window size (250) & OOD drift threshold (8%).
    window_size = 250
    windows_created = 0
    for w_idx, start in enumerate(range(0, len(inserted_comments), window_size), start=1):
        batch = inserted_comments[start : start + window_size]
        if not batch:
            continue
        ood_count = sum(int(c["is_ood"]) for c in batch)
        auto_count = sum(1 for c in batch if c["action_type"] == "AUTO_REPLY")
        ood_rate = round(ood_count / len(batch), 4)
        auto_rate = round(auto_count / len(batch), 4)
        store.upsert_monitoring_window(
            {
                "window_id": f"demo-window-{w_idx:04d}",
                "window_index": w_idx,
                "sample_count": len(batch),
                "ood_count": ood_count,
                "ood_rate": ood_rate,
                "auto_reply_rate": auto_rate,
                "drift_alert": 1 if ood_rate >= 0.08 else 0,
                "model_version": model_version,
                "created_at": batch[-1]["created_at"],
            }
        )
        windows_created += 1

    store.save_serving_state(
        {
            "active_alias": "v6",
            "model_version": model_version,
            "schema_version": schema_version,
            "intent_count": int(scope["intent_count"]),
            "ood_threshold": ood_threshold,
            "extra_learned_intents": [],
            "inference_mode": "modal_with_fallback",
            "auto_scheduler_enabled": 0,
            "mlflow_champion_version": "7",
        }
    )

    return {
        "seeded": True,
        "db_path": str(store.db_path),
        "posts_count": len(DEMO_POSTS),
        "comments_seeded": len(inserted_comments),
        "test_pool_rows": len(pool_rows),
        "vietnamese_showcase_rows": len(VIETNAMESE_SHOWCASE_COMMENTS),
        "tickets_created": tickets_created,
        "ood_reviews_created": len(ood_items_for_clustering),
        "clusters_formed": len(clusters),
        "cluster_backend": clusterer.backend,
        "windows_created": windows_created,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Seed the Luma Travel & Dining Social Care demo database."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_SOCIAL_CARE_DB,
        help="Path to the Social Care SQLite database.",
    )
    parser.add_argument(
        "--test-pool",
        type=Path,
        default=DEFAULT_TEST_POOL,
        help="Path to the held-out CLINC150 test_pool.jsonl file.",
    )
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing demo data before seeding.",
    )
    parser.add_argument(
        "--no-fastembed",
        action="store_true",
        help="Force sklearn TF-IDF clustering fallback instead of local fastembed.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = seed_social_care_demo(
        db_path=args.db,
        test_pool_path=args.test_pool,
        limit=args.limit,
        reset=args.reset,
        prefer_fastembed=not args.no_fastembed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
