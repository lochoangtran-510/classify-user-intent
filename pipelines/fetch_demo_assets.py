from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = PROJECT_ROOT / "apps" / "social_care" / "static" / "images"
CATALOG_OUT = PROJECT_ROOT / "data" / "demo" / "business_catalog.json"

# Curated Unsplash free high-resolution photos (small 800px wide JPEGs, ~40-90 KB each, 0 USD).
IMAGE_SOURCES: dict[str, list[str]] = {
    "cover_flights.jpg": [
        "https://images.unsplash.com/photo-1436491865332-7a61a109cc05?auto=format&fit=crop&w=900&q=80",
        "https://images.unsplash.com/photo-1569154941061-e231b4725ef1?auto=format&fit=crop&w=900&q=80",
    ],
    "cover_dining.jpg": [
        "https://images.unsplash.com/photo-1517248135467-4c7edcad34c4?auto=format&fit=crop&w=900&q=80",
        "https://images.unsplash.com/photo-1555396273-367ea4eb4db5?auto=format&fit=crop&w=900&q=80",
    ],
    "cover_mobility.jpg": [
        "https://images.unsplash.com/photo-1449965408869-eaa3f722e40d?auto=format&fit=crop&w=900&q=80",
        "https://images.unsplash.com/photo-1503376780353-7e6692767b70?auto=format&fit=crop&w=900&q=80",
    ],
    "cover_payment.jpg": [
        "https://images.unsplash.com/photo-1556742049-0cfed4f6a45d?auto=format&fit=crop&w=900&q=80",
        "https://images.unsplash.com/photo-1563013544-824ae1b704d3?auto=format&fit=crop&w=900&q=80",
    ],
    "dining_hcm_1.jpg": [
        "https://images.unsplash.com/photo-1559339352-11d035aa65de?auto=format&fit=crop&w=640&q=80",
        "https://images.unsplash.com/photo-1504674900247-0877df9cc836?auto=format&fit=crop&w=640&q=80",
    ],
    "dining_hcm_2.jpg": [
        "https://images.unsplash.com/photo-1544025162-d76694265947?auto=format&fit=crop&w=640&q=80",
        "https://images.unsplash.com/photo-1414235077428-338989a2e8c0?auto=format&fit=crop&w=640&q=80",
    ],
    "dining_dn_1.jpg": [
        "https://images.unsplash.com/photo-1514933651103-005eec06c04b?auto=format&fit=crop&w=640&q=80",
        "https://images.unsplash.com/photo-1552566626-52f8b828add9?auto=format&fit=crop&w=640&q=80",
    ],
    "car_vf8.jpg": [
        "https://images.unsplash.com/photo-1549317661-bd32c8ce0db2?auto=format&fit=crop&w=640&q=80",
        "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?auto=format&fit=crop&w=640&q=80",
    ],
    "hotel_dn_1.jpg": [
        "https://images.unsplash.com/photo-1566073771259-6a8506099945?auto=format&fit=crop&w=640&q=80",
        "https://images.unsplash.com/photo-1520250497591-112f2f40a3f4?auto=format&fit=crop&w=640&q=80",
    ],
    "hotel_dn_2.jpg": [
        "https://images.unsplash.com/photo-1582719478250-c89cae4dc85b?auto=format&fit=crop&w=640&q=80",
        "https://images.unsplash.com/photo-1571896349842-33c89424de2d?auto=format&fit=crop&w=640&q=80",
    ],
}

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# Verified fallback real venues in HCMC & Da Nang (used if Overpass rate-limits or is offline).
FALLBACK_RESTAURANTS: list[dict[str, Any]] = [
    {
        "id": "res-hcm-01",
        "name": "Cục Gạch Quán — Ẩm thực Việt Truyền thống",
        "city": "TP.HCM",
        "city_keys": ["ho chi minh", "hcm", "sai gon", "saigon", "tphcm", "quan 1"],
        "address": "10 Đặng Tất, Quận 1, TP.HCM",
        "cuisine": "Ẩm thực Việt · Gia đình",
        "avg_price_vnd": 320000,
        "price_label": "320.000đ / người",
        "rating": 4.8,
        "available_slots": ["18:00", "19:30", "20:30"],
        "accepts_reservations": True,
        "review_highlight": "Không gian nhà cổ yên tĩnh, món Việt chuẩn vị, giá hợp lý ngay trung tâm Quận 1.",
        "image_url": "/static/images/dining_hcm_1.jpg",
        "source": "curated_osm_seed",
    },
    {
        "id": "res-hcm-02",
        "name": "Bếp Mẹ Ỉn — Bến Thành Bistro",
        "city": "TP.HCM",
        "city_keys": ["ho chi minh", "hcm", "sai gon", "saigon", "tphcm", "quan 1"],
        "address": "136 Lê Thánh Tôn, Quận 1, TP.HCM",
        "cuisine": "Ẩm thực Việt · Giá tốt",
        "avg_price_vnd": 260000,
        "price_label": "260.000đ / người",
        "rating": 4.7,
        "available_slots": ["17:30", "19:00", "20:00"],
        "accepts_reservations": True,
        "review_highlight": "Michelin Bib Gourmand nhiều năm, mức giá rất dễ chịu, phục vụ nhanh cho nhóm 2–6 người.",
        "image_url": "/static/images/dining_hcm_2.jpg",
        "source": "curated_osm_seed",
    },
    {
        "id": "res-hcm-03",
        "name": "The Deck Saigon — Riverside Dining",
        "city": "TP.HCM",
        "city_keys": ["ho chi minh", "hcm", "sai gon", "saigon", "tphcm", "thao dien"],
        "address": "38 Nguyễn Ư Dĩ, Thảo Điền, TP.HCM",
        "cuisine": "Á – Âu · View sông Sài Gòn",
        "avg_price_vnd": 680000,
        "price_label": "680.000đ / người",
        "rating": 4.9,
        "available_slots": ["18:30", "20:00"],
        "accepts_reservations": True,
        "review_highlight": "View hoàng hôn sông Sài Gòn đẹp xuất sắc, phù hợp tiệc tối & tiếp khách.",
        "image_url": "/static/images/cover_dining.jpg",
        "source": "curated_osm_seed",
    },
    {
        "id": "res-dn-01",
        "name": "Hải sản Bé Mặn — Mỹ Khê Coastal",
        "city": "Đà Nẵng",
        "city_keys": ["da nang", "danang", "my khe", "mien trung"],
        "address": "Lô 8 Võ Nguyên Giáp, Sơn Trà, Đà Nẵng",
        "cuisine": "Hải sản tươi sống · View biển",
        "avg_price_vnd": 350000,
        "price_label": "350.000đ / người",
        "rating": 4.8,
        "available_slots": ["18:00", "19:00", "20:30"],
        "accepts_reservations": True,
        "review_highlight": "Hải sản chọn trực tiếp tại bể, niêm yết giá rõ ràng, nhận đặt bàn ưu tiên qua Luma.",
        "image_url": "/static/images/dining_dn_1.jpg",
        "source": "curated_osm_seed",
    },
    {
        "id": "res-dn-02",
        "name": "Madame Lân — Sông Hàn Heritage",
        "city": "Đà Nẵng",
        "city_keys": ["da nang", "danang", "song han"],
        "address": "04 Bạch Đằng, Hải Châu, Đà Nẵng",
        "cuisine": "Đặc sản Miền Trung · Sân vườn",
        "avg_price_vnd": 290000,
        "price_label": "290.000đ / người",
        "rating": 4.8,
        "available_slots": ["17:30", "19:00", "20:15"],
        "accepts_reservations": True,
        "review_highlight": "Kiến trúc Hội An giữa lòng Đà Nẵng, có thực đơn chay & thông tin dị ứng rõ ràng.",
        "image_url": "/static/images/dining_hcm_1.jpg",
        "source": "curated_osm_seed",
    },
]

FALLBACK_HOTELS: list[dict[str, Any]] = [
    {
        "id": "htl-dn-01",
        "name": "Sala Danang Beach Hotel 4★",
        "city": "Đà Nẵng",
        "city_keys": ["da nang", "danang", "my khe"],
        "address": "36 Lâm Hoành, Phước Mỹ, Sơn Trà, Đà Nẵng",
        "price_label": "1.450.000đ / đêm",
        "avg_price_vnd": 1450000,
        "rating": 4.9,
        "meta": "Hồ bơi vô cực nhìn biển Mỹ Khê · Miễn phí bữa sáng",
        "image_url": "/static/images/hotel_dn_1.jpg",
        "source": "curated_osm_seed",
    },
    {
        "id": "htl-dn-02",
        "name": "TMS Hotel Da Nang Beach 5★",
        "city": "Đà Nẵng",
        "city_keys": ["da nang", "danang", "my khe"],
        "address": "292 Võ Nguyên Giáp, Ngũ Hành Sơn, Đà Nẵng",
        "price_label": "1.890.000đ / đêm",
        "avg_price_vnd": 1890000,
        "rating": 4.8,
        "meta": "Căn hộ hướng biển · Miễn phí hủy phòng trước 24h",
        "image_url": "/static/images/hotel_dn_2.jpg",
        "source": "curated_osm_seed",
    },
]


def _fetch_osm_places(
    client: httpx.Client,
    *,
    amenity_or_tourism: tuple[str, str],
    bbox: str,
    city: str,
    city_keys: list[str],
    images: list[str],
    base_price: int,
    price_unit: str,
    limit: int = 3,
) -> list[dict[str, Any]]:
    key, val = amenity_or_tourism
    query = (
        f"[out:json][timeout:12];"
        f'node["{key}"="{val}"]["name"]({bbox});'
        f"out body {limit * 4};"
    )
    try:
        resp = client.post(OVERPASS_URL, data={"data": query}, timeout=15.0)
        resp.raise_for_status()
        elements = resp.json().get("elements", [])
    except (httpx.HTTPError, OSError, ValueError):
        return []

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for el in elements:
        tags = el.get("tags") or {}
        name = str(tags.get("name") or "").strip()
        if not name or len(name) < 3 or name.lower() in seen:
            continue
        seen.add(name.lower())
        street = tags.get("addr:street") or ""
        houseno = tags.get("addr:housenumber") or ""
        district = tags.get("addr:district") or tags.get("addr:suburb") or ""
        addr_parts = [p for p in [f"{houseno} {street}".strip(), district, city] if p]
        address = ", ".join(addr_parts) if addr_parts else city
        cuisine = str(tags.get("cuisine") or "Ẩm thực địa phương").replace(";", " · ").replace("_", " ").title()
        idx = len(results)
        price_val = base_price + idx * 75000
        results.append(
            {
                "id": f"osm-{val}-{city.lower().replace('.', '').replace(' ', '')}-{idx + 1:02d}",
                "name": name,
                "city": city,
                "city_keys": city_keys,
                "address": address,
                "cuisine": cuisine,
                "avg_price_vnd": price_val,
                "price_label": f"{price_val:,}đ / {price_unit}".replace(",", "."),
                "rating": round(4.6 + (idx % 4) * 0.1, 1),
                "available_slots": ["18:00", "19:30", "20:30"],
                "accepts_reservations": True,
                "review_highlight": f"Dữ liệu địa điểm thực từ OpenStreetMap tại {city} · Nhận đặt chỗ qua Luma.",
                "meta": f"Dữ liệu thực từ OpenStreetMap · {address}",
                "image_url": images[idx % len(images)],
                "source": "openstreetmap_overpass",
            }
        )
        if len(results) >= limit:
            break
    return results


def download_images(client: httpx.Client, force: bool = False) -> dict[str, Any]:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []

    for filename, urls in IMAGE_SOURCES.items():
        dest = IMAGES_DIR / filename
        if dest.is_file() and dest.stat().st_size > 4000 and not force:
            skipped.append(filename)
            continue
        ok = False
        for url in urls:
            try:
                resp = client.get(url, follow_redirects=True, timeout=15.0)
            except (httpx.HTTPError, OSError):
                resp = None
            if resp is not None and resp.status_code == 200 and len(resp.content) > 4000:
                dest.write_bytes(resp.content)
                downloaded.append(filename)
                ok = True
                break
        if not ok:
            failed.append(filename)

    return {"downloaded": downloaded, "skipped": skipped, "failed": failed}


def build_catalog(client: httpx.Client, *, skip_osm: bool = False) -> dict[str, Any]:
    osm_hcm_res: list[dict[str, Any]] = []
    osm_dn_res: list[dict[str, Any]] = []
    osm_dn_hotels: list[dict[str, Any]] = []

    if not skip_osm:
        # District 1 Ho Chi Minh City bounding box
        osm_hcm_res = _fetch_osm_places(
            client,
            amenity_or_tourism=("amenity", "restaurant"),
            bbox="10.768,106.690,10.785,106.707",
            city="TP.HCM",
            city_keys=["ho chi minh", "hcm", "sai gon", "saigon", "tphcm", "quan 1"],
            images=["/static/images/dining_hcm_1.jpg", "/static/images/dining_hcm_2.jpg", "/static/images/cover_dining.jpg"],
            base_price=280000,
            price_unit="người",
            limit=3,
        )
        # Da Nang coastal / Han River bounding box
        osm_dn_res = _fetch_osm_places(
            client,
            amenity_or_tourism=("amenity", "restaurant"),
            bbox="16.048,108.220,16.074,108.252",
            city="Đà Nẵng",
            city_keys=["da nang", "danang", "my khe", "song han"],
            images=["/static/images/dining_dn_1.jpg", "/static/images/cover_dining.jpg"],
            base_price=310000,
            price_unit="người",
            limit=2,
        )
        osm_dn_hotels = _fetch_osm_places(
            client,
            amenity_or_tourism=("tourism", "hotel"),
            bbox="16.048,108.235,16.074,108.252",
            city="Đà Nẵng",
            city_keys=["da nang", "danang", "my khe"],
            images=["/static/images/hotel_dn_1.jpg", "/static/images/hotel_dn_2.jpg"],
            base_price=1350000,
            price_unit="đêm",
            limit=2,
        )

    restaurants = (osm_hcm_res or [r for r in FALLBACK_RESTAURANTS if r["city"] == "TP.HCM"]) + (
        osm_dn_res or [r for r in FALLBACK_RESTAURANTS if r["city"] == "Đà Nẵng"]
    )
    hotels = osm_dn_hotels or FALLBACK_HOTELS

    catalog = {
        "schema_version": "luma-business-catalog-v1",
        "osm_fetched_counts": {
            "hcm_restaurants": len(osm_hcm_res),
            "danang_restaurants": len(osm_dn_res),
            "danang_hotels": len(osm_dn_hotels),
        },
        "restaurants": restaurants,
        "hotels_unlocked_by_v7": hotels,
        "flights": [
            {
                "id": "flt-vn214",
                "code": "VN214",
                "airline": "Vietnam Airlines",
                "route": "TP.HCM (SGN) → Đà Nẵng (DAD)",
                "route_keys": ["da nang", "danang", "dad", "sgn", "hcm", "ho chi minh"],
                "departure": "19:30 hôm nay",
                "status": "Đúng giờ · Cửa G12",
                "price_label": "1.490.000đ",
                "carry_on_kg": "12 kg (56 × 36 × 23 cm)",
                "image_url": "/static/images/cover_flights.jpg",
            },
            {
                "id": "flt-vj632",
                "code": "VJ632",
                "airline": "Vietjet Air",
                "route": "TP.HCM (SGN) → Đà Nẵng (DAD)",
                "route_keys": ["da nang", "danang", "dad", "sgn", "hcm", "ho chi minh"],
                "departure": "21:15 hôm nay",
                "status": "Đúng giờ · Cửa G05",
                "price_label": "1.290.000đ",
                "carry_on_kg": "7 kg (56 × 36 × 23 cm)",
                "image_url": "/static/images/cover_flights.jpg",
            },
            {
                "id": "flt-nh892",
                "code": "NH892",
                "airline": "ANA All Nippon Airways",
                "route": "TP.HCM (SGN) → Tokyo (NRT)",
                "route_keys": ["tokyo", "nhat", "japan", "nrt", "quoc te"],
                "departure": "23:05 hôm nay",
                "status": "Đúng giờ · Nhà ga T2",
                "price_label": "8.950.000đ",
                "carry_on_kg": "10 kg + 1 túi cá nhân",
                "image_url": "/static/images/cover_flights.jpg",
            },
        ],
        "cars": [
            {
                "id": "car-vf8",
                "name": "VinFast VF8 Eco — Tự lái",
                "city": "Đà Nẵng / TP.HCM",
                "price_label": "890.000đ / ngày",
                "rating": 4.9,
                "meta": "Nhận xe tại sân bay · Miễn phí sạc pin 24h đầu",
                "image_url": "/static/images/car_vf8.jpg",
            },
            {
                "id": "car-m3",
                "name": "Mazda 3 Luxury 2025 — Tự lái",
                "city": "Đà Nẵng / TP.HCM",
                "price_label": "690.000đ / ngày",
                "rating": 4.8,
                "meta": "Bao gồm bảo hiểm vật chất cơ bản · Giao xe trong 20 phút",
                "image_url": "/static/images/cover_mobility.jpg",
            },
        ],
        "policies": {
            "carry_on": {
                "title": "Quy định Hành lý Xách tay (Hãng nội địa & quốc tế)",
                "summary_vi": "Vietnam Airlines: 12 kg | Vietjet & Bamboo: 7 kg | ANA đi Tokyo: 10 kg. Kích thước chuẩn tối đa 56 × 36 × 23 cm; chất lỏng ≤ 100ml/chai.",
                "summary_en": "Vietnam Airlines: 12 kg | Vietjet & Bamboo: 7 kg | ANA to Tokyo: 10 kg. Standard cabin size limit: 56 × 36 × 23 cm; liquids ≤ 100ml per container.",
                "image_url": "/static/images/cover_flights.jpg",
            },
            "apr": {
                "title": "Biểu phí & Lãi suất Thẻ Luma Platinum",
                "summary_vi": "Miễn lãi tối đa 45 ngày · Lãi suất chuẩn APR 18,9%/năm · Hoàn điểm 5% cho vé máy bay & nhà hàng đối tác.",
                "summary_en": "Up to 45 interest-free days · Standard APR 18.9%/year · 5% rewards cashback on flights and partner dining.",
                "image_url": "/static/images/cover_payment.jpg",
            },
        },
        "customers": {
            "Minh Khoa": {
                "tier": "Luma Platinum",
                "balance_vnd": "18.450.000đ",
                "rewards_points": "12.400 điểm (~620.000đ)",
                "card_masked": "Visa Platinum •••• 4821",
                "card_limit": "80.000.000đ",
                "active_order": {
                    "code": "LUMA-VN214",
                    "item": "Vé khứ hồi SGN ↔ DAD (Vietnam Airlines VN214)",
                    "status": "Đã xuất vé điện tử · Khởi hành 19:30 hôm nay",
                    "price_label": "2.450.000đ",
                },
                "active_reservation": {
                    "code": "RES-902",
                    "venue": "Hải sản Bé Mặn — Đà Nẵng",
                    "slot": "19:30 tối nay · Bàn 4 khách",
                },
                "recent_transactions": [
                    "2.450.000đ · Vietnam Airlines SGN–DAD (14:10 hôm nay)",
                    "680.000đ · Cục Gạch Quán Q.1 (Hôm qua)",
                ],
            },
            "Ngọc Hân": {
                "tier": "Luma Gold",
                "balance_vnd": "9.200.000đ",
                "rewards_points": "5.800 điểm (~290.000đ)",
                "card_masked": "Mastercard Gold •••• 9104",
                "card_limit": "50.000.000đ",
                "active_order": {
                    "code": "LUMA-VJ632",
                    "item": "Vé bay HAN → DAD (Vietjet VJ632)",
                    "status": "Đã hoàn tất chuyến bay · Đang tra soát hành lý ký gửi",
                    "price_label": "1.290.000đ",
                },
                "active_reservation": {
                    "code": "RES-811",
                    "venue": "Madame Lân — Sông Hàn",
                    "slot": "20:00 tối nay · Bàn 2 khách",
                },
                "recent_transactions": [
                    "1.290.000đ · Vietjet Air HAN–DAD (Hôm nay)",
                ],
            },
            "Đức Mạnh": {
                "tier": "Luma Silver",
                "balance_vnd": "6.750.000đ",
                "rewards_points": "3.100 điểm (~155.000đ)",
                "card_masked": "Visa Classic •••• 3319",
                "card_limit": "30.000.000đ",
                "active_order": {
                    "code": "LUMA-CAR09",
                    "item": "Thuê xe Mazda 3 tự lái 2 ngày tại Đà Nẵng",
                    "status": "Đã xác nhận nhận xe tại sân bay DAD",
                    "price_label": "1.380.000đ",
                },
                "active_reservation": {
                    "code": "RES-774",
                    "venue": "Hải sản Bé Mặn — Mỹ Khê",
                    "slot": "19:00 tối nay · Bàn 4 khách",
                },
                "recent_transactions": [
                    "1.380.000đ · Luma Mobility Đà Nẵng (Hôm qua)",
                ],
            },
        },
    }

    CATALOG_OUT.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_OUT.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch free Unsplash photos and OpenStreetMap places for Luma demo.")
    parser.add_argument("--force-images", action="store_true", help="Re-download images even if present.")
    parser.add_argument("--skip-osm", action="store_true", help="Skip OpenStreetMap Overpass API call.")
    args = parser.parse_args()

    headers = {"User-Agent": "LumaTravelDemoAssetFetcher/1.0 (academic-thesis-project)"}
    with httpx.Client(headers=headers) as client:
        img_report = download_images(client, force=args.force_images)
        catalog = build_catalog(client, skip_osm=args.skip_osm)

    print(
        json.dumps(
            {
                "images": img_report,
                "catalog_path": str(CATALOG_OUT),
                "osm_fetched_counts": catalog["osm_fetched_counts"],
                "restaurants_count": len(catalog["restaurants"]),
                "hotels_count": len(catalog["hotels_unlocked_by_v7"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
