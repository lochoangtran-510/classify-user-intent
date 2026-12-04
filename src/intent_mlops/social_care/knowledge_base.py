from __future__ import annotations

import json
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BUSINESS_CATALOG_PATH = PROJECT_ROOT / "data" / "demo" / "business_catalog.json"

_DEFAULT_MINIMAL_CATALOG: dict[str, Any] = {
    "restaurants": [],
    "hotels_unlocked_by_v7": [],
    "flights": [],
    "cars": [],
    "policies": {},
    "customers": {},
}


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", str(text).replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn").lower()


@lru_cache(maxsize=2)
def load_business_catalog(path: Path = BUSINESS_CATALOG_PATH) -> dict[str, Any]:
    if not path.is_file():
        return dict(_DEFAULT_MINIMAL_CATALOG)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else dict(_DEFAULT_MINIMAL_CATALOG)
    except (OSError, ValueError):
        return dict(_DEFAULT_MINIMAL_CATALOG)


def _detect_city_filter(folded: str) -> str | None:
    if any(k in folded for k in ("ho chi minh", "tphcm", "tp hcm", "hcm", "sai gon", "saigon", "quan 1", "thao dien")):
        return "TP.HCM"
    if any(k in folded for k in ("da nang", "danang", "my khe", "song han", "son tra")):
        return "Đà Nẵng"
    if any(k in folded for k in ("tokyo", "nhat ban", "japan")):
        return "Tokyo"
    return None


def _wants_budget_sort(folded: str) -> bool:
    return any(k in folded for k in ("gia tot", "gia re", "binh dan", "tiet kiem", "good price", "cheap", "budget", "affordable"))


def _restaurant_cards(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    for r in items[:3]:
        slots = ", ".join(r.get("available_slots", ["18:00", "19:30"]))
        cards.append(
            {
                "kind": "restaurant",
                "title": r["name"],
                "subtitle": r.get("address", r.get("city", "")),
                "price": r.get("price_label", ""),
                "rating": f"{r.get('rating', 4.8)} ★",
                "meta": f"{r.get('cuisine', '')} · Bàn trống: {slots}",
                "badge": r.get("city", "Đối tác"),
                "image_url": r.get("image_url", "/static/images/cover_dining.jpg"),
            }
        )
    return cards


def enrich_reply_with_business_data(
    *,
    predicted_intent: str,
    detected_lang: str,
    original_text: str,
    normalized_en_text: str,
    author_name: str,
    channel: str,
    is_ood: bool,
    base_reply_text: str | None,
    action_type: str,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Ground auto-replies in real business catalog records and attach visual Rich Cards."""
    if is_ood or action_type == "OOD_BLOCK":
        return None, []

    catalog = load_business_catalog()
    lang = "vi" if detected_lang == "vi" else "en"
    folded = _fold(f"{original_text} {normalized_en_text}")
    city = _detect_city_filter(folded)
    budget = _wants_budget_sort(folded)

    # 1. Dining intents -> real HCMC / Da Nang restaurants with photos & prices
    if predicted_intent in {
        "restaurant_reservation",
        "restaurant_suggestion",
        "accept_reservations",
        "restaurant_reviews",
        "how_busy",
    }:
        restaurants = list(catalog.get("restaurants", []))
        matched = [r for r in restaurants if city and r.get("city") == city] if city in {"TP.HCM", "Đà Nẵng"} else restaurants
        if not matched:
            matched = restaurants
        if budget:
            matched.sort(key=lambda x: int(x.get("avg_price_vnd", 500000)))
        top = matched[:3]
        if top:
            names = ", ".join(f"{r['name']} ({r['price_label']})" for r in top[:2])
            if lang == "vi":
                city_note = f" tại {city}" if city in {"TP.HCM", "Đà Nẵng"} else ""
                price_note = " mức giá tốt nhất" if budget else ""
                if predicted_intent == "accept_reservations":
                    reply = (
                        f"Có ạ! Các nhà hàng đối tác Luma{city_note} đều nhận đặt bàn trực tuyến (xác nhận trong 60 giây). "
                        f"Gợi ý nổi bật{price_note}: {names} — mời bạn xem khung giờ trống bên dưới."
                    )
                elif predicted_intent == "restaurant_reviews":
                    reply = (
                        f"Đánh giá thực khách mới nhất{city_note} đạt 4.7–4.9★. "
                        f"Nổi bật có {names}; xem chi tiết đánh giá và giờ trống ngay dưới đây."
                    )
                else:
                    reply = (
                        f"Mình đã lọc sẵn các nhà hàng{price_note}{city_note} đang còn bàn trống tối nay: {names}. "
                        "Bạn chọn nhà hàng phù hợp ở thẻ bên dưới để giữ bàn ngay nhé!"
                    )
            else:
                city_note = f" in {city}" if city in {"TP.HCM", "Đà Nẵng"} else ""
                price_note = " best-value" if budget else ""
                reply = (
                    f"Here are our top{price_note} partner restaurants{city_note} with live table availability tonight: "
                    f"{names}. Select a venue below to reserve instantly."
                )
            return reply, _restaurant_cards(top)

    # 2. Flights & carry-on baggage policy
    if predicted_intent in {"carry_on", "book_flight", "flight_status"}:
        flights = list(catalog.get("flights", []))
        if city == "Tokyo":
            chosen = [f for f in flights if "Tokyo" in f.get("route", "")] or flights[:2]
        elif city == "Đà Nẵng":
            chosen = [f for f in flights if "Đà Nẵng" in f.get("route", "")] or flights[:2]
        else:
            chosen = flights[:2]

        policy = catalog.get("policies", {}).get("carry_on", {})
        cards = [
            {
                "kind": "flight",
                "title": f"{f['airline']} · {f['code']}",
                "subtitle": f["route"],
                "price": f["price_label"],
                "rating": f["status"],
                "meta": f"Khởi hành: {f['departure']} · Xách tay: {f['carry_on_kg']}",
                "badge": "Chuyến bay",
                "image_url": f.get("image_url", "/static/images/cover_flights.jpg"),
            }
            for f in chosen[:2]
        ]
        if predicted_intent == "carry_on" and policy:
            reply = policy["summary_vi"] if lang == "vi" else policy["summary_en"]
            return reply, cards
        if chosen:
            first = chosen[0]
            if lang == "vi":
                reply = (
                    f"Lịch bay cập nhật: {first['airline']} {first['code']} ({first['route']}) khởi hành {first['departure']} — "
                    f"trạng thái {first['status']}, giá từ {first['price_label']}."
                )
            else:
                reply = (
                    f"Live flight schedule: {first['airline']} {first['code']} ({first['route']}) departs {first['departure']} — "
                    f"status {first['status']}, from {first['price_label']}."
                )
            return reply, cards

    # 3. Self-drive Car Rental
    if predicted_intent == "car_rental":
        cars = list(catalog.get("cars", []))[:2]
        if cars:
            cards = [
                {
                    "kind": "car",
                    "title": c["name"],
                    "subtitle": c["city"],
                    "price": c["price_label"],
                    "rating": f"{c['rating']} ★",
                    "meta": c["meta"],
                    "badge": "Thuê xe",
                    "image_url": c.get("image_url", "/static/images/cover_mobility.jpg"),
                }
                for c in cars
            ]
            reply = (
                "Luma hiện có sẵn xe tự lái nhận ngay tại sân bay TP.HCM & Đà Nẵng (từ 690.000đ/ngày, kèm bảo hiểm cơ bản):"
                if lang == "vi"
                else "Self-drive cars are ready for instant airport pickup in HCMC & Da Nang (from 690,000 VND/day with basic insurance):"
            )
            return reply, cards

    # 4. Card policy (public safe info)
    if predicted_intent in {"apr", "interest_rate"}:
        pol = catalog.get("policies", {}).get("apr", {})
        if pol:
            reply = pol["summary_vi"] if lang == "vi" else pol["summary_en"]
            cards = [
                {
                    "kind": "policy",
                    "title": pol["title"],
                    "subtitle": "Chính sách công khai · Luma Card",
                    "price": "APR 18,9%/năm",
                    "rating": "45 ngày miễn lãi",
                    "meta": "Hoàn điểm 5% vé bay & nhà hàng đối tác",
                    "badge": "Chính sách thẻ",
                    "image_url": pol.get("image_url", "/static/images/cover_payment.jpg"),
                }
            ]
            return reply, cards

    # 5. Customer-specific private profile lookups (strictly for private_dm!)
    customers = catalog.get("customers", {})
    profile = customers.get(author_name) or customers.get("Minh Khoa")
    if channel == "private_dm" and profile:
        if predicted_intent == "order_status":
            order = profile["active_order"]
            cards = [
                {
                    "kind": "order",
                    "title": f"Đơn hàng {order['code']}",
                    "subtitle": order["item"],
                    "price": order["price_label"],
                    "rating": "Đã xác nhận",
                    "meta": order["status"],
                    "badge": f"Hồ sơ {author_name}",
                    "image_url": "/static/images/cover_flights.jpg",
                }
            ]
            reply = (
                f"Đơn hàng gần nhất của {author_name} là {order['code']} ({order['item']}): {order['status']}."
                if lang == "vi"
                else f"Your latest order {order['code']} ({order['item']}): {order['status']}."
            )
            return reply, cards

        if predicted_intent in {"balance", "rewards_balance", "transactions", "credit_limit"}:
            tx = " · ".join(profile.get("recent_transactions", [])[:2])
            cards = [
                {
                    "kind": "account",
                    "title": f"{profile['card_masked']} · {profile['tier']}",
                    "subtitle": f"Số dư: {profile['balance_vnd']} · Hạn mức: {profile['card_limit']}",
                    "price": profile["rewards_points"],
                    "rating": "Đang hoạt động",
                    "meta": f"Giao dịch gần đây: {tx}",
                    "badge": "Riêng tư 1-1",
                    "image_url": "/static/images/cover_payment.jpg",
                }
            ]
            reply = (
                f"Thông tin tài khoản {author_name} ({profile['card_masked']}): số dư hiện tại {profile['balance_vnd']}, "
                f"hạn mức {profile['card_limit']}, điểm thưởng {profile['rewards_points']}."
                if lang == "vi"
                else f"Account summary for {author_name} ({profile['card_masked']}): balance {profile['balance_vnd']}, "
                f"credit limit {profile['card_limit']}, rewards {profile['rewards_points']}."
            )
            return reply, cards

        if predicted_intent == "cancel_reservation" and profile.get("active_reservation"):
            resv = profile["active_reservation"]
            cards = [
                {
                    "kind": "reservation",
                    "title": f"Đặt bàn {resv['code']} · {resv['venue']}",
                    "subtitle": resv["slot"],
                    "price": "Đang xử lý hủy",
                    "rating": "Ưu tiên cao",
                    "meta": "Miễn phí hủy trước 2 giờ so với giờ hẹn",
                    "badge": "Ticket CSKH",
                    "image_url": "/static/images/dining_dn_1.jpg",
                }
            ]
            reply = (
                f"Đã tiếp nhận yêu cầu hủy đặt bàn {resv['code']} tại {resv['venue']} ({resv['slot']}). "
                "Hệ thống đã mở Ticket ưu tiên cao cho Ban Nhà hàng xác nhận miễn phí hủy ngay."
                if lang == "vi"
                else f"We received your cancellation request for booking {resv['code']} at {resv['venue']} ({resv['slot']}). "
                "A HIGH-priority dining ticket has been opened."
            )
            return reply, cards

    # 6. Unlocked NEW intents after MLOps Promote (V7-demo: book_hotel, exchange_rate, international_fees)
    if predicted_intent == "book_hotel":
        hotels = list(catalog.get("hotels_unlocked_by_v7", []))[:2]
        if hotels:
            cards = [
                {
                    "kind": "hotel",
                    "title": h["name"],
                    "subtitle": h.get("address", h.get("city", "Đà Nẵng")),
                    "price": h["price_label"],
                    "rating": f"{h.get('rating', 4.8)} ★",
                    "meta": h.get("meta", "Phòng hướng biển · Miễn phí hủy 24h"),
                    "badge": "Mới mở khóa (MLOps V7)",
                    "image_url": h.get("image_url", "/static/images/hotel_dn_1.jpg"),
                }
                for h in hotels
            ]
            reply = (
                "Dịch vụ Đặt phòng Khách sạn đã được kích hoạt sau chu kỳ cập nhật MLOps! "
                "Dưới đây là 2 khách sạn biển Đà Nẵng nổi bật đang còn phòng cuối tuần này:"
                if lang == "vi"
                else "Hotel Booking is now live after our latest MLOps promotion! "
                "Here are 2 top beachfront hotels in Da Nang available this weekend:"
            )
            return reply, cards

    if predicted_intent == "exchange_rate":
        cards = [
            {
                "kind": "fx",
                "title": "Tỷ giá Tham chiếu Luma FX (Cập nhật hôm nay)",
                "subtitle": "1 USD ≈ 25.420 VND · 1 JPY ≈ 168 VND · 1 EUR ≈ 27.610 VND",
                "price": "Phí chuyển đổi ưu đãi",
                "rating": "Mới học (V7)",
                "meta": "Áp dụng cho thanh toán vé máy bay & đặt phòng quốc tế",
                "badge": "MLOps V7",
                "image_url": "/static/images/cover_payment.jpg",
            }
        ]
        reply = (
            "Tỷ giá tham chiếu hôm nay trên Luma: 1 USD ≈ 25.420 VND | 1 JPY ≈ 168 VND | 1 EUR ≈ 27.610 VND."
            if lang == "vi"
            else "Today's Luma reference FX rates: 1 USD ≈ 25,420 VND | 1 JPY ≈ 168 VND | 1 EUR ≈ 27,610 VND."
        )
        return reply, cards

    if predicted_intent == "international_fees":
        cards = [
            {
                "kind": "policy",
                "title": "Biểu phí Giao dịch Quốc tế — Thẻ Luma",
                "subtitle": "Phí ngoại tệ: 1,5% (Platinum) · 2,2% (Standard)",
                "price": "0% tại đối tác Luma",
                "rating": "Mới học (V7)",
                "meta": "Áp dụng tại Nhật Bản, Singapore, châu Âu và 180+ quốc gia",
                "badge": "MLOps V7",
                "image_url": "/static/images/cover_payment.jpg",
            }
        ]
        reply = (
            "Phí giao dịch quốc tế của thẻ Luma Platinum là 1,5%/giao dịch ngoại tệ (và miễn 0% phí khi thanh toán trực tiếp trên hệ sinh thái Luma)."
            if lang == "vi"
            else "Luma Platinum international transaction fee is 1.5% on foreign currency spend (0% fee on direct Luma ecosystem bookings)."
        )
        return reply, cards

    return base_reply_text, []
