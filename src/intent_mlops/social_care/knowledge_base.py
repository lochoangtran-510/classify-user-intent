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


def detect_service_kind(text: str) -> str | None:
    """Detect which Luma service vertical a message refers to (car, flight, hotel, restaurant)."""
    folded = _fold(text)
    if any(
        k in folded
        for k in (
            "thue xe",
            "xe tu lai",
            "dat xe",
            "car rental",
            "rental car",
            "rent a car",
            "vinfast",
            "vf8",
            "vf 8",
            "accent",
            "o to",
        )
    ):
        return "car"
    if any(
        k in folded
        for k in (
            "ve may bay",
            "chuyen bay",
            "may bay",
            "flight",
            "airline",
            "vn214",
            "vietnam airlines",
            "bamboo",
            "vietjet",
        )
    ):
        return "flight"
    if any(
        k in folded
        for k in (
            "khach san",
            "dat phong",
            "phong nghi",
            "hotel",
            "resort",
        )
    ):
        return "hotel"
    if any(
        k in folded
        for k in (
            "nha hang",
            "dat ban",
            "giu ban",
            "hai san",
            "be man",
            "cuc gach",
            "restaurant",
            "dining",
            "table",
        )
    ):
        return "restaurant"
    return None


_SERVICE_DISPLAY: dict[str, dict[str, str]] = {
    "car": {
        "vi": "thuê xe",
        "en": "car rental",
        "team_vi": "Ban Thuê xe",
        "team_en": "Mobility & Car Rental team",
        "department": "MOBILITY_CAR",
        "image_url": "/static/images/car_vf8.jpg",
        "policy_vi": "Miễn phí hủy trước 6 giờ so với giờ nhận xe",
        "policy_en": "Free cancellation up to 6 hours before pickup",
    },
    "flight": {
        "vi": "vé máy bay",
        "en": "flight",
        "team_vi": "Ban Vé máy bay",
        "team_en": "Flight Operations team",
        "department": "TRAVEL_OPS",
        "image_url": "/static/images/cover_flights.jpg",
        "policy_vi": "Hỗ trợ kiểm tra điều kiện hoàn/đổi vé theo hạng ghế",
        "policy_en": "Fare refund/change eligibility verified per ticket class",
    },
    "hotel": {
        "vi": "phòng khách sạn",
        "en": "hotel",
        "team_vi": "Ban Lưu trú & Khách sạn",
        "team_en": "Hospitality team",
        "department": "HOSPITALITY",
        "image_url": "/static/images/hotel_dn_1.jpg",
        "policy_vi": "Miễn phí hủy trước 24 giờ so với giờ nhận phòng",
        "policy_en": "Free cancellation up to 24 hours before check-in",
    },
    "restaurant": {
        "vi": "đặt bàn nhà hàng",
        "en": "restaurant reservation",
        "team_vi": "Ban Nhà hàng",
        "team_en": "Dining Reservations team",
        "department": "DINING_RESERVATIONS",
        "image_url": "/static/images/dining_dn_1.jpg",
        "policy_vi": "Miễn phí hủy trước 2 giờ so với giờ hẹn",
        "policy_en": "Free cancellation up to 2 hours before reservation time",
    },
}


_HOTEL_ENTITY_KEYWORDS: tuple[str, ...] = (
    "khach san",
    "dat phong",
    "phong nghi",
    "hotel",
    "resort",
    "homestay",
    "motel",
    "hostel",
)

_FLIGHT_ENTITY_KEYWORDS: tuple[str, ...] = (
    "ve may bay",
    "chuyen bay",
    "may bay",
    "hang bay",
    "flight",
    "airline",
    "plane ticket",
    "airfare",
    "vn214",
    "vj632",
    "nh892",
    "vietnam airlines",
    "vietjet",
    "bamboo",
)

_DINING_ENTITY_KEYWORDS: tuple[str, ...] = (
    "nha hang",
    "dat ban",
    "giu ban",
    "quan an",
    "bua toi",
    "bua trua",
    "hai san",
    "restaurant",
    "dining",
    "table",
    "dinner",
    "lunch",
    "bistro",
)

_HOTEL_NEAR_OOD_CONFUSION_INTENTS: frozenset[str] = frozenset(
    {
        "book_flight",
        "flight_status",
        "travel_suggestion",
        "restaurant_reservation",
        "restaurant_suggestion",
        "accept_reservations",
        "restaurant_reviews",
        "how_busy",
        "order",
    }
)


def is_unlearned_hotel_scope_mismatch(
    *,
    text: str,
    predicted_intent: str,
    active_intents: frozenset[str],
) -> bool:
    """Defense-in-Depth guardrail for near-OOD hotel queries before `book_hotel` is learned.

    When `book_hotel` is not in `active_intents` (e.g. Champion V6 / V0), short utterances
    such as "I want to book a hotel in Ho Chi Minh City" can land slightly below the frozen
    prototype cosine threshold and collide with near-OOD travel/dining intents (`book_flight`,
    `restaurant_reservation`, `travel_suggestion`). If the utterance explicitly refers to a
    hotel/accommodation and does NOT mention the predicted intent's own vertical, block it
    safely as OOD instead of returning mismatched flight/restaurant cards.
    """
    if "book_hotel" in active_intents:
        return False
    if predicted_intent not in _HOTEL_NEAR_OOD_CONFUSION_INTENTS:
        return False

    folded = _fold(text)
    if not any(k in folded for k in _HOTEL_ENTITY_KEYWORDS):
        return False

    if predicted_intent in {"book_flight", "flight_status"} and any(
        k in folded for k in _FLIGHT_ENTITY_KEYWORDS
    ):
        return False
    if predicted_intent in {
        "restaurant_reservation",
        "restaurant_suggestion",
        "accept_reservations",
        "restaurant_reviews",
        "how_busy",
    } and any(k in folded for k in _DINING_ENTITY_KEYWORDS):
        return False
    return not (
        predicted_intent == "order"
        and any(k in folded for k in ("don hang", "order status", "voucher", "mua goi"))
    )


def department_for_cancel_service(text: str) -> str:
    kind = detect_service_kind(text)
    if kind and kind in _SERVICE_DISPLAY:
        return _SERVICE_DISPLAY[kind]["department"]
    return "DINING_RESERVATIONS"


def _booking_card(booking: dict[str, Any], *, author_name: str, cancelling: bool = False) -> dict[str, Any]:
    kind = str(booking.get("kind", "order")).lower()
    info = _SERVICE_DISPLAY.get(kind, _SERVICE_DISPLAY["restaurant"])
    booking_id = str(booking.get("booking_id", "BK"))
    title = str(booking.get("title", "Dịch vụ Luma"))
    price = str(booking.get("price", ""))
    meta = str(booking.get("meta", ""))
    return {
        "kind": kind,
        "title": f"Đơn {booking_id} · {title}",
        "subtitle": price or meta or f"Khách hàng {author_name}",
        "price": "Đang xử lý hủy" if cancelling else (price or "Đã xác nhận"),
        "rating": "Ưu tiên cao" if cancelling else str(booking.get("status", "CONFIRMED")),
        "meta": info["policy_vi"] if cancelling else (meta or f"Trạng thái: {booking.get('status', 'CONFIRMED')}"),
        "badge": "Ticket CSKH" if cancelling else f"Hồ sơ {author_name}",
        "image_url": info["image_url"],
    }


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
    customer_bookings: list[dict[str, Any]] | None = None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Ground auto-replies in real business catalog records and attach visual Rich Cards."""
    if is_ood or action_type == "OOD_BLOCK":
        return None, []

    catalog = load_business_catalog()
    lang = "vi" if detected_lang == "vi" else "en"
    folded = _fold(f"{original_text} {normalized_en_text}")
    city = _detect_city_filter(folded)
    budget = _wants_budget_sort(folded)
    service_kind = detect_service_kind(folded)
    bookings = list(customer_bookings or [])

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
            matched_booking = next(
                (b for b in bookings if service_kind and str(b.get("kind", "")).lower() == service_kind),
                None,
            )
            if matched_booking is not None:
                info = _SERVICE_DISPLAY.get(service_kind or "restaurant", _SERVICE_DISPLAY["restaurant"])
                b_id = matched_booking["booking_id"]
                b_title = matched_booking["title"]
                b_price = matched_booking.get("price", "")
                b_status = matched_booking.get("status", "CONFIRMED")
                cards = [_booking_card(matched_booking, author_name=author_name, cancelling=False)]
                reply = (
                    f"Đơn {info['vi']} gần nhất của {author_name} là {b_id} ({b_title}"
                    f"{' · ' + b_price if b_price else ''}): trạng thái {b_status}."
                    if lang == "vi"
                    else f"Your latest {info['en']} booking is {b_id} ({b_title}): status {b_status}."
                )
                return reply, cards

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
            if bookings:
                cards.append(_booking_card(bookings[0], author_name=author_name, cancelling=False))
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

        if predicted_intent == "cancel_reservation":
            # Ground cancellation in real SQLite bookings & requested service kind first
            # (never wrongly assume a car/flight/hotel cancellation is a restaurant table!).
            matched_booking = None
            if service_kind:
                matched_booking = next(
                    (b for b in bookings if str(b.get("kind", "")).lower() == service_kind),
                    None,
                )
            elif bookings:
                matched_booking = bookings[0]

            if matched_booking is not None:
                b_kind = str(matched_booking.get("kind", service_kind or "restaurant")).lower()
                info = _SERVICE_DISPLAY.get(b_kind, _SERVICE_DISPLAY["restaurant"])
                b_id = matched_booking["booking_id"]
                b_title = matched_booking["title"]
                b_price = matched_booking.get("price", "")
                cards = [_booking_card(matched_booking, author_name=author_name, cancelling=True)]
                reply = (
                    f"Đã tiếp nhận yêu cầu hủy đơn {info['vi']} {b_id} ({b_title}"
                    f"{' · ' + b_price if b_price else ''}). "
                    f"Hệ thống đã mở Ticket ưu tiên cao cho {info['team_vi']} xác nhận hủy ngay."
                    if lang == "vi"
                    else f"We received your cancellation request for {info['en']} booking {b_id} ({b_title}). "
                    f"A HIGH-priority ticket has been opened for the {info['team_en']}."
                )
                return reply, cards

            if service_kind == "flight" and profile.get("active_order"):
                order = profile["active_order"]
                info = _SERVICE_DISPLAY["flight"]
                cards = [
                    {
                        "kind": "flight",
                        "title": f"Đơn {order['code']} · {order['item']}",
                        "subtitle": order["price_label"],
                        "price": "Đang xử lý hủy",
                        "rating": "Ưu tiên cao",
                        "meta": info["policy_vi"],
                        "badge": "Ticket CSKH",
                        "image_url": info["image_url"],
                    }
                ]
                reply = (
                    f"Đã tiếp nhận yêu cầu hủy đơn vé máy bay {order['code']} ({order['item']}). "
                    f"Hệ thống đã mở Ticket ưu tiên cao cho {info['team_vi']} kiểm tra điều kiện hoàn/hủy ngay."
                    if lang == "vi"
                    else f"We received your cancellation request for flight order {order['code']} ({order['item']}). "
                    f"A HIGH-priority ticket has been opened for the {info['team_en']}."
                )
                return reply, cards

            if service_kind in {"car", "hotel"}:
                info = _SERVICE_DISPLAY[service_kind]
                cards = [
                    {
                        "kind": service_kind,
                        "title": f"Yêu cầu hủy dịch vụ {info['vi']}",
                        "subtitle": f"Hồ sơ {author_name}",
                        "price": "Đang xử lý hủy",
                        "rating": "Ưu tiên cao",
                        "meta": info["policy_vi"],
                        "badge": "Ticket CSKH",
                        "image_url": info["image_url"],
                    }
                ]
                reply = (
                    f"Đã tiếp nhận yêu cầu hủy dịch vụ {info['vi']} của {author_name}. "
                    f"Hệ thống đã mở Ticket ưu tiên cao chuyển thẳng {info['team_vi']} kiểm tra mã đơn và xác nhận hủy ngay."
                    if lang == "vi"
                    else f"We received your {info['en']} cancellation request. "
                    f"A HIGH-priority ticket has been opened for the {info['team_en']} to verify and process immediately."
                )
                return reply, cards

            if profile.get("active_reservation"):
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
