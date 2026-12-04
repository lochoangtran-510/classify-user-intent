from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
V0_MANIFEST_PATH = PROJECT_ROOT / "configs" / "modal_v0_manifest.json"
V5_MANIFEST_PATH = PROJECT_ROOT / "configs" / "modal_candidate5_manifest.json"
V6_MANIFEST_PATH = (
    PROJECT_ROOT / "runtime" / "modal" / "full-stream-20260928" / "champion" / "serving_manifest.json"
)
V6_MANIFEST_FALLBACK_PATH = PROJECT_ROOT / "configs" / "modal_v6_manifest.json"


def resolve_v6_manifest_path() -> Path:
    """Return runtime V6 serving manifest if present, else tracked configs/modal_v6_manifest.json."""
    if V6_MANIFEST_PATH.is_file():
        return V6_MANIFEST_PATH
    return V6_MANIFEST_FALLBACK_PATH
LABEL_REGISTRY_PATH = (
    PROJECT_ROOT / "data" / "processed" / "clinc_cgid_90_20_20_20_v1" / "label_registry.json"
)

DEFAULT_V6_OOD_THRESHOLD = 0.12085819244384767
DEFAULT_V0_OOD_THRESHOLD = 0.141937255859375

DEMO_POSTS: tuple[dict[str, str], ...] = (
    {
        "post_id": "post-travel-flights",
        "slug": "hcm-danang-tokyo-flights",
        "category": "travel",
        "title_vi": "Vé máy bay TP.HCM ↔ Đà Nẵng / Tokyo & Hành lý",
        "title_en": "Flights HCMC ↔ Da Nang / Tokyo & Baggage Guide",
        "price_label": "Từ 1.290.000đ",
        "badge": "Bay & Du lịch",
        "summary_vi": (
            "Đặt vé bay nội địa & quốc tế, tra cứu tình trạng chuyến bay, "
            "hành lý xách tay, visa và hỗ trợ thất lạc hành lý 24/7."
        ),
    },
    {
        "post_id": "post-dining-fine",
        "slug": "coastal-fine-dining-reservations",
        "category": "dining",
        "title_vi": "Chuỗi Nhà hàng Ẩm thực Biển & Đặt bàn Cao cấp",
        "title_en": "Coastal Fine Dining & Priority Table Reservations",
        "price_label": "Ưu đãi 20%",
        "badge": "Nhà hàng & Ẩm thực",
        "summary_vi": (
            "Đặt bàn trực tuyến tại 120+ nhà hàng đối tác, xem đánh giá thực khách, "
            "giờ cao điểm và thông tin dinh dưỡng / nguyên liệu món ăn."
        ),
    },
    {
        "post_id": "post-mobility-car",
        "slug": "self-drive-car-rental-travel-care",
        "category": "mobility",
        "title_vi": "Gói Thuê xe Tự lái & Bảo hiểm Du lịch Quốc tế",
        "title_en": "Self-Drive Car Rental & International Travel Care",
        "price_label": "Từ 690.000đ/ngày",
        "badge": "Thuê xe & Di chuyển",
        "summary_vi": (
            "Thuê xe tự lái nhận tại sân bay, cảnh báo hành trình, tư vấn ổ cắm điện, "
            "tiêm chủng du lịch và đặt xe đưa đón."
        ),
    },
    {
        "post_id": "post-payment-cards",
        "slug": "international-card-rewards-checkout",
        "category": "payment",
        "title_vi": "Cổng Thanh toán Thẻ Quốc tế & Đổi điểm Thưởng",
        "title_en": "Global Card Checkout, Billing & Rewards Hub",
        "price_label": "Hoàn điểm 5%",
        "badge": "Thẻ & Thanh toán",
        "summary_vi": (
            "Kiểm tra hạn mức, số dư, điểm thưởng, lịch sử giao dịch, trạng thái đơn hàng "
            "và xử lý khẩn cấp sự cố thẻ / gian lận."
        ),
    },
)

URGENT_TICKET_RULES: dict[str, tuple[str, str]] = {
    "report_lost_card": ("PAYMENT_CARDS", "URGENT"),
    "report_fraud": ("PAYMENT_CARDS", "URGENT"),
    "card_declined": ("PAYMENT_CARDS", "URGENT"),
    "damaged_card": ("PAYMENT_CARDS", "URGENT"),
    "freeze_account": ("PAYMENT_CARDS", "URGENT"),
    "lost_luggage": ("TRAVEL_FLIGHT", "URGENT"),
    "travel_alert": ("TRAVEL_FLIGHT", "URGENT"),
    "cancel_reservation": ("DINING_BOOKING", "HIGH"),
}

# Personal, financial, or account-specific intents that realistically belong in a
# 1-to-1 private support chat (Direct Message) rather than a public post comment wall.
PRIVATE_INTENTS: frozenset[str] = frozenset(
    {
        "report_lost_card",
        "report_fraud",
        "card_declined",
        "damaged_card",
        "freeze_account",
        "pin_change",
        "balance",
        "bill_balance",
        "bill_due",
        "min_payment",
        "pay_bill",
        "transactions",
        "spending_history",
        "credit_limit",
        "credit_limit_change",
        "credit_score",
        "improve_credit_score",
        "expiration_date",
        "new_card",
        "application_status",
        "rewards_balance",
        "redeem_rewards",
        "routing",
        "order_checks",
        "order",
        "order_status",
        "cancel_reservation",
        "confirm_reservation",
        "lost_luggage",
        "travel_notification",
        "transfer",
        "account_blocked",
        "replacement_card_duration",
    }
)


def is_private_intent(intent: str) -> bool:
    """Return True when an intent involves private/account-specific support."""
    return intent in PRIVATE_INTENTS


def default_channel_for_intent(intent: str) -> str:
    """Return 'private_dm' for personal/financial intents and 'public_comment' for public Q&A."""
    return "private_dm" if is_private_intent(intent) else "public_comment"

CORE_COMMERCE_INTENTS: frozenset[str] = frozenset(
    {
        # travel & mobility
        "book_flight",
        "car_rental",
        "carry_on",
        "flight_status",
        "international_visa",
        "lost_luggage",
        "plug_type",
        "translate",
        "travel_alert",
        "travel_notification",
        "travel_suggestion",
        "vaccines",
        "book_hotel",
        "exchange_rate",
        "timezone",
        # dining
        "accept_reservations",
        "cancel_reservation",
        "confirm_reservation",
        "cook_time",
        "food_last",
        "how_busy",
        "ingredient_substitution",
        "ingredients_list",
        "meal_suggestion",
        "nutrition_info",
        "restaurant_reservation",
        "restaurant_reviews",
        "restaurant_suggestion",
        "calories",
        # payment, cards, banking & orders
        "application_status",
        "apr",
        "balance",
        "bill_balance",
        "bill_due",
        "card_declined",
        "credit_limit",
        "credit_limit_change",
        "credit_score",
        "damaged_card",
        "expiration_date",
        "freeze_account",
        "improve_credit_score",
        "interest_rate",
        "international_fees",
        "min_payment",
        "new_card",
        "order",
        "order_checks",
        "order_status",
        "pay_bill",
        "pin_change",
        "redeem_rewards",
        "replacement_card_duration",
        "report_fraud",
        "report_lost_card",
        "rewards_balance",
        "routing",
        "spending_history",
        "transactions",
        "transfer",
        "account_blocked",
        # small talk
        "are_you_a_bot",
        "do_you_have_pets",
        "goodbye",
        "greeting",
        "how_old_are_you",
        "thank_you",
        "what_are_your_hobbies",
        "what_can_i_ask_you",
        "what_is_your_name",
        "where_are_you_from",
        "who_do_you_work_for",
        "who_made_you",
    }
)

_BILINGUAL_REPLIES: dict[str, dict[str, str]] = {
    # Travel & Flights
    "book_flight": {
        "en": (
            "You can book domestic and international flights directly on Luma Travel. "
            "Select your route, cabin class, and dates on the Flights card for instant e-tickets."
        ),
        "vi": (
            "Bạn có thể đặt vé máy bay nội địa & quốc tế trực tiếp trên Luma Travel. "
            "Vui lòng chọn chặng bay, ngày đi và hạng vé tại thẻ Vé máy bay để xuất vé điện tử ngay."
        ),
    },
    "flight_status": {
        "en": (
            "Live flight status updates are synced every 5 minutes. Enter your booking code or "
            "flight number under 'My Trips' to check gate, boarding time, and delay alerts."
        ),
        "vi": (
            "Trạng thái chuyến bay được cập nhật mỗi 5 phút. Bạn hãy nhập mã đặt chỗ hoặc số hiệu "
            "chuyến bay ở mục 'Chuyến đi của tôi' để xem giờ khởi hành, cửa ra tàu bay và cảnh báo trễ chuyến."
        ),
    },
    "carry_on": {
        "en": (
            "Standard Economy includes 1 carry-on bag up to 7 kg (56x36x23 cm) plus 1 small personal item. "
            "Business fares allow 2 carry-on pieces up to 14 kg total."
        ),
        "vi": (
            "Hạng Phổ thông tiêu chuẩn được mang 1 kiện hành lý xách tay tối đa 7 kg (56x36x23 cm) "
            "và 1 túi cá nhân nhỏ; hạng Thương gia được mang 2 kiện với tổng trọng lượng đến 14 kg."
        ),
    },
    "travel_suggestion": {
        "en": (
            "For coastal getaways this season, we recommend Da Nang–Hoi An (3D2N) or Tokyo autumn routes "
            "with bundled airport pickup and dining vouchers."
        ),
        "vi": (
            "Gợi ý nổi bật mùa này: gói Đà Nẵng – Hội An (3N2Đ) hoặc đường bay Tokyo kết hợp đưa đón "
            "sân bay và voucher nhà hàng đối tác."
        ),
    },
    "international_visa": {
        "en": (
            "Visa rules depend on your passport and destination. Check the interactive Visa Checklist "
            "on your booking summary before departure."
        ),
        "vi": (
            "Yêu cầu visa phụ thuộc vào hộ chiếu và điểm đến. Bạn có thể kiểm tra mục 'Hồ sơ Visa & Nhập cảnh' "
            "trong chi tiết hành trình trước khi khởi hành."
        ),
    },
    "vaccines": {
        "en": (
            "Most routes require no mandatory vaccines beyond routine immunizations; we display destination "
            "health advisories right after route selection."
        ),
        "vi": (
            "Đa số chặng bay hiện không yêu cầu tiêm chủng bắt buộc ngoài khuyến cáo y tế thông thường; "
            "hệ thống sẽ hiển thị hướng dẫn sức khỏe theo điểm đến ngay khi bạn chọn chặng."
        ),
    },
    "plug_type": {
        "en": (
            "Vietnam commonly uses Types A, C, and F (220V); Japan uses Type A/B (100V). "
            "Universal adapters are available as a travel add-on."
        ),
        "vi": (
            "Việt Nam dùng phổ biến ổ cắm loại A, C, F (220V); Nhật Bản dùng loại A/B (100V). "
            "Bạn có thể thêm bộ chuyển đổi đa năng ở bước tiện ích hành lý."
        ),
    },
    "translate": {
        "en": (
            "Our built-in Travel Phrase Helper supports quick EN/VI/JP expressions at airports, "
            "hotels, and partner restaurants."
        ),
        "vi": (
            "Trợ lý dịch nhanh du lịch của Luma hỗ trợ các mẫu câu thông dụng Anh–Việt–Nhật tại sân bay "
            "và nhà hàng đối tác."
        ),
    },
    "travel_notification": {
        "en": (
            "Travel notice recorded! Your card and booking profile stay protected while you are abroad "
            "with real-time trip alerts enabled."
        ),
        "vi": (
            "Đã ghi nhận thông báo hành trình quốc tế! Thẻ thanh toán và hồ sơ chuyến đi của bạn sẽ được "
            "bảo vệ liên tục khi bạn di chuyển ở nước ngoài."
        ),
    },
    "car_rental": {
        "en": (
            "Self-drive cars can be picked up directly at airport terminals with full insurance options "
            "and 24/7 roadside support."
        ),
        "vi": (
            "Bạn có thể nhận xe tự lái ngay tại sảnh sân bay với gói bảo hiểm toàn diện và hỗ trợ kỹ thuật 24/7."
        ),
    },
    "lost_luggage": {
        "en": (
            "We are very sorry your luggage is delayed/missing. An URGENT ticket has been escalated to our "
            "Flight & Baggage Desk—please keep your baggage claim tag ready; an agent will contact you shortly."
        ),
        "vi": (
            "Chúng tôi rất tiếc về sự cố thất lạc hành lý của bạn. Hệ thống đã mở Ticket KHẨN CẤP tới Ban Hỗ trợ "
            "Bay & Hành lý — vui lòng giữ cuống thẻ hành lý, chuyên viên sẽ liên hệ xử lý ngay."
        ),
    },
    "travel_alert": {
        "en": (
            "An URGENT Travel Operations ticket has been opened to check weather/advisory disruptions for your "
            "itinerary and arrange flexible rebooking if needed."
        ),
        "vi": (
            "Hệ thống đã tạo Ticket KHẨN CẤP gửi Ban Điều hành Bay để kiểm tra cảnh báo hành trình và hỗ trợ "
            "đổi lịch linh hoạt cho bạn."
        ),
    },
    # Newly promoted demo intent (when V7-demo is active)
    "book_hotel": {
        "en": (
            "Hotel booking is now live on Luma Travel! Browse partner beachfront resorts in Da Nang, "
            "Hoi An, and central Tokyo with instant confirmation and member discounts."
        ),
        "vi": (
            "Tính năng đặt phòng khách sạn đã chính thức mở trên Luma Travel! Bạn có thể đặt resort ven biển "
            "Đà Nẵng, Hội An hoặc khách sạn trung tâm Tokyo kèm xác nhận tức thì."
        ),
    },
    # Dining
    "accept_reservations": {
        "en": (
            "Yes! All Luma Coastal Fine Dining partners accept online table reservations with instant "
            "seat confirmation and priority check-in."
        ),
        "vi": (
            "Có ạ! Toàn bộ nhà hàng đối tác Luma đều nhận đặt bàn trực tuyến, xác nhận chỗ ngay và ưu tiên "
            "nhận bàn khi đến."
        ),
    },
    "restaurant_reservation": {
        "en": (
            "Please choose your preferred dining time, party size, and seating zone on the Dining card "
            "to lock in your reservation."
        ),
        "vi": (
            "Bạn hãy chọn khung giờ, số khách và khu vực ngồi trên thẻ Đặt bàn Nhà hàng để giữ chỗ ngay nhé."
        ),
    },
    "restaurant_reviews": {
        "en": (
            "Our Coastal Fine Dining collection averages 4.8/5 from verified diners, highlighted for fresh "
            "seafood, ocean-view terraces, and attentive service."
        ),
        "vi": (
            "Chuỗi nhà hàng đối tác đạt trung bình 4,8/5 từ khách đã dùng bữa, nổi bật với hải sản tươi, "
            "không gian hướng biển và phục vụ chu đáo."
        ),
    },
    "restaurant_suggestion": {
        "en": (
            "Top picks tonight: La Maison Seafront (Da Nang) for sunset seafood or Sora Teppan for "
            "chef-table tasting menus."
        ),
        "vi": (
            "Gợi ý tối nay: La Maison Seafront (Đà Nẵng) cho tiệc hải sản ngắm hoàng hôn hoặc Sora Teppan "
            "với thực đơn biểu diễn tại bàn."
        ),
    },
    "how_busy": {
        "en": (
            "Peak dining hours are 18:30–20:30. Booking at least 2 hours ahead guarantees minimal wait time."
        ),
        "vi": (
            "Khung giờ cao điểm tại nhà hàng là 18:30–20:30. Bạn nên đặt trước ít nhất 2 giờ để không phải chờ bàn."
        ),
    },
    "nutrition_info": {
        "en": (
            "Full nutrition macros and allergen badges (shellfish, nuts, gluten, dairy) are listed under "
            "each menu item on the partner restaurant page."
        ),
        "vi": (
            "Bảng thông tin dinh dưỡng và cảnh báo dị ứng (hải sản có vỏ, hạt, gluten, sữa) được hiển thị "
            "đầy đủ bên dưới từng món trên trang nhà hàng."
        ),
    },
    "ingredients_list": {
        "en": (
            "Ingredient lists for every signature dish are available in the Menu Details drawer; notify us "
            "of any food allergies in your reservation notes."
        ),
        "vi": (
            "Danh sách nguyên liệu chi tiết từng món có trong mục 'Chi tiết thực đơn'; bạn có thể ghi chú "
            "dị ứng thực phẩm khi đặt bàn."
        ),
    },
    "ingredient_substitution": {
        "en": (
            "Partner chefs gladly accommodate dairy-free, gluten-free, or vegetarian substitutions—just add "
            "your request in the reservation note."
        ),
        "vi": (
            "Bếp đối tác sẵn sàng thay thế nguyên liệu phù hợp chế độ ăn chay, không sữa hoặc không gluten; "
            "bạn chỉ cần ghi chú khi xác nhận bàn."
        ),
    },
    "cancel_reservation": {
        "en": (
            "We have opened a HIGH-priority Dining Support ticket to process your reservation cancellation "
            "promptly and waive fees when within policy."
        ),
        "vi": (
            "Hệ thống đã mở Ticket ưu tiên CAO chuyển Ban Đặt bàn Nhà hàng để hỗ trợ hủy đặt bàn nhanh chóng "
            "và kiểm tra miễn phí hủy theo chính sách."
        ),
    },
    # Orders, Cards & Banking
    "order": {
        "en": (
            "Your booking/voucher order can be placed directly from checkout using saved cards or reward points."
        ),
        "vi": (
            "Bạn có thể hoàn tất đặt dịch vụ hoặc gói ưu đãi trực tiếp tại cổng thanh toán bằng thẻ hoặc điểm thưởng."
        ),
    },
    "order_status": {
        "en": (
            "You can track live voucher issuance and order fulfillment status inside 'My Orders'. "
            "E-tickets and dining codes are typically delivered within 60 seconds."
        ),
        "vi": (
            "Bạn có thể theo dõi trạng thái đơn hàng & mã ưu đãi theo thời gian thực tại mục 'Đơn hàng của tôi'; "
            "vé và voucher điện tử thường được phát hành trong vòng 60 giây."
        ),
    },
    "rewards_balance": {
        "en": (
            "Check your available Luma Rewards points in the Payment & Rewards Hub—every card checkout earns "
            "up to 5% cashback in redeemable points."
        ),
        "vi": (
            "Bạn có thể xem số điểm thưởng Luma hiện có tại mục Ưu đãi Thẻ; mỗi giao dịch được hoàn đến 5% giá trị."
        ),
    },
    "redeem_rewards": {
        "en": (
            "Redeem your reward points directly at step 2 of checkout to discount flights, car rentals, or dining."
        ),
        "vi": (
            "Bạn có thể đổi điểm thưởng trực tiếp tại bước thanh toán để giảm trừ ngay cho vé máy bay, thuê xe hoặc đặt bàn."
        ),
    },
    "apr": {
        "en": (
            "Partner travel card APR terms range from 18.9%–24.9% p.a. with 0% installment plans on flight bundles."
        ),
        "vi": (
            "Lãi suất thẻ đối tác (APR) áp dụng theo biểu phí từng hạng thẻ, kèm ưu đãi trả góp 0% cho gói vé máy bay."
        ),
    },
    "credit_limit": {
        "en": (
            "Your available credit limit and pending authorizations are visible in real time under Card Overview."
        ),
        "vi": (
            "Hạn mức tín dụng khả dụng và các khoản tạm giữ được hiển thị theo thời gian thực tại mục Tổng quan Thẻ."
        ),
    },
    "balance": {
        "en": (
            "Your linked wallet and card balance updates immediately after each transaction in the Payment Hub."
        ),
        "vi": (
            "Số dư ví và tài khoản thanh toán của bạn được cập nhật tức thì sau mỗi giao dịch tại Cổng Thanh toán."
        ),
    },
    "bill_balance": {
        "en": (
            "Your current statement balance and minimum due date are shown under Billing Summary."
        ),
        "vi": (
            "Dư nợ sao kê hiện tại và hạn thanh toán tối thiểu được hiển thị rõ trong mục Tổng hợp Hóa đơn."
        ),
    },
    "pay_bill": {
        "en": (
            "You can settle your card statement instantly via bank transfer, QR Pay, or linked debit account."
        ),
        "vi": (
            "Bạn có thể thanh toán sao kê thẻ ngay lập tức qua chuyển khoản, QR Pay hoặc tài khoản liên kết."
        ),
    },
    "transactions": {
        "en": (
            "Recent travel, dining, and merchant charges are itemized with timestamps in your Transaction Feed."
        ),
        "vi": (
            "Lịch sử giao dịch gần nhất (vé máy bay, nhà hàng, hoàn tiền) được liệt kê chi tiết trong Sao kê giao dịch."
        ),
    },
    "spending_history": {
        "en": (
            "View monthly spending breakdowns across Flights, Dining, and Mobility in your Payment Analytics."
        ),
        "vi": (
            "Bạn có thể xem biểu đồ chi tiêu theo từng nhóm Bay, Ẩm thực và Thuê xe trong mục Thống kê chi tiêu."
        ),
    },
    "application_status": {
        "en": (
            "Card and travel-credit applications are reviewed within 24 hours; check live verification status "
            "in the Payment Hub."
        ),
        "vi": (
            "Hồ sơ đăng ký thẻ ưu đãi được xét duyệt trong 24 giờ; bạn có thể tra cứu tiến độ trực tiếp tại Cổng Thanh toán."
        ),
    },
    "routing": {
        "en": (
            "Bank routing / SWIFT details for international settlement are displayed inside Account & Settlement Info."
        ),
        "vi": (
            "Thông tin mã định tuyến ngân hàng / SWIFT dùng cho đối soát được hiển thị trong mục Thông tin Tài khoản."
        ),
    },
    "card_declined": {
        "en": (
            "We noticed your card payment was declined. An URGENT ticket has been sent to our Payment & Cards "
            "team to verify gateway limits and help you complete checkout safely."
        ),
        "vi": (
            "Rất xin lỗi vì giao dịch thẻ của bạn bị từ chối! Hệ thống đã mở Ticket KHẨN CẤP tới Ban Thanh toán & Thẻ "
            "để kiểm tra cổng thanh toán và hỗ trợ bạn hoàn tất đơn hàng ngay."
        ),
    },
    "damaged_card": {
        "en": (
            "An URGENT Payment & Cards ticket has been created for your damaged card. We can issue a virtual "
            "replacement immediately so your trip payments aren't interrupted."
        ),
        "vi": (
            "Hệ thống đã tạo Ticket KHẨN CẤP hỗ trợ thẻ bị hư hỏng. Bạn có thể kích hoạt thẻ ảo tạm thời để tiếp tục "
            "thanh toán trong khi chờ cấp lại thẻ vật lý."
        ),
    },
    "report_lost_card": {
        "en": (
            "Your lost-card report has triggered an URGENT security ticket. Please lock the card in-app immediately; "
            "our Payment Security team is reviewing recent activity right now."
        ),
        "vi": (
            "Báo mất thẻ của bạn đã được chuyển thành Ticket KHẨN CẤP tới Ban An toàn Thẻ. Vui lòng bật khóa thẻ "
            "tạm thời; chuyên viên đang rà soát giao dịch và hỗ trợ cấp lại thẻ ngay."
        ),
    },
    "report_fraud": {
        "en": (
            "An URGENT Fraud Protection ticket has been opened immediately. All suspicious authorizations are being "
            "flagged and a specialist will contact you right away."
        ),
        "vi": (
            "Hệ thống đã mở Ticket KHẨN CẤP tới Ban Phòng chống Gian lận! Giao dịch bất thường đang được khoanh vùng "
            "bảo vệ và chuyên viên sẽ liên hệ bạn ngay lập tức."
        ),
    },
    "freeze_account": {
        "en": (
            "An URGENT Account Security ticket has been escalated to place a protective freeze on your account "
            "and verify your identity."
        ),
        "vi": (
            "Yêu cầu khóa bảo vệ tài khoản của bạn đã được chuyển thành Ticket KHẨN CẤP tới Ban An toàn Tài khoản "
            "để phong tỏa tạm thời và xác minh ngay."
        ),
    },
    # Small talk
    "greeting": {
        "en": (
            "Hello! Welcome to Luma Travel & Dining. Ask me about flights, baggage, car rentals, "
            "restaurant reservations, or card checkout anytime!"
        ),
        "vi": (
            "Xin chào! Chào mừng bạn đến với Luma Travel & Dining. Mình có thể hỗ trợ tra cứu vé máy bay, "
            "hành lý, đặt bàn nhà hàng, thuê xe hoặc thanh toán thẻ!"
        ),
    },
    "thank_you": {
        "en": "You're very welcome! Wishing you a smooth journey and wonderful dining experiences with Luma.",
        "vi": "Rất hân hạnh được hỗ trợ bạn! Chúc bạn có chuyến đi thuận lợi và bữa ăn thật trọn vẹn cùng Luma.",
    },
    "goodbye": {
        "en": "Goodbye! Feel free to leave a comment anytime you need travel, dining, or payment support.",
        "vi": "Tạm biệt bạn! Bất cứ khi nào cần hỗ trợ du lịch, đặt bàn hoặc thanh toán, bạn cứ nhắn lại nhé.",
    },
    "are_you_a_bot": {
        "en": (
            "I'm Luma Care AI—an automated assistant with an OOD safety guardrail. Complex issues or new requests "
            "are always escalated to human specialists."
        ),
        "vi": (
            "Mình là Trợ lý AI Luma Care có màng lọc an toàn OOD. Các sự cố khẩn cấp hoặc yêu cầu mới ngoài phạm vi "
            "đều được chuyển thẳng tới nhân viên CSKH."
        ),
    },
    "who_made_you": {
        "en": (
            "I was built by the Luma Travel & Dining MLOps team using Qwen3-4B continual intent routing "
            "and prototype OOD protection."
        ),
        "vi": (
            "Mình được phát triển bởi đội ngũ Luma Travel & Dining MLOps với mô hình phân loại intent liên tục "
            "Qwen3-4B và cổng bảo vệ OOD."
        ),
    },
    "what_can_i_ask_you": {
        "en": (
            "You can ask about flight status, carry-on rules, car rentals, restaurant bookings & reviews, "
            "order status, card rewards, or report urgent card/luggage incidents."
        ),
        "vi": (
            "Bạn có thể hỏi về trạng thái chuyến bay, hành lý xách tay, thuê xe tự lái, đặt bàn & đánh giá nhà hàng, "
            "tra đơn hàng, ưu đãi thẻ hoặc báo sự cố thẻ/hành lý."
        ),
    },
}


@dataclass(frozen=True)
class ActionDecision:
    action_type: str  # 'AUTO_REPLY' | 'URGENT_TICKET' | 'OOD_BLOCK'
    reply_text: str | None
    ticket_department: str | None = None
    ticket_priority: str | None = None
    ticket_summary: str | None = None
    out_of_policy: bool = False


@lru_cache(maxsize=1)
def _load_label_registry() -> dict[str, Any]:
    if LABEL_REGISTRY_PATH.is_file():
        return json.loads(LABEL_REGISTRY_PATH.read_text(encoding="utf-8"))
    return {}


@lru_cache(maxsize=8)
def load_manifest_intents(alias: str) -> frozenset[str]:
    normalized = alias.lower()
    if normalized == "v0" and V0_MANIFEST_PATH.is_file():
        data = json.loads(V0_MANIFEST_PATH.read_text(encoding="utf-8"))
        return frozenset(data.get("intent_to_domain", {}).keys())
    if normalized == "v5" and V5_MANIFEST_PATH.is_file():
        data = json.loads(V5_MANIFEST_PATH.read_text(encoding="utf-8"))
        return frozenset(data.get("intent_to_domain", {}).keys())
    v6_manifest_path = resolve_v6_manifest_path()
    if v6_manifest_path.is_file():
        data = json.loads(v6_manifest_path.read_text(encoding="utf-8"))
        return frozenset(data.get("intent_to_domain", {}).keys())
    return frozenset(_BILINGUAL_REPLIES.keys())


def get_model_scope_info(
    alias: str,
    extra_learned_intents: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    normalized = alias.lower()
    if normalized == "v0":
        manifest = json.loads(V0_MANIFEST_PATH.read_text(encoding="utf-8"))
        intents = frozenset(manifest["intent_to_domain"].keys())
        return {
            "active_alias": "v0",
            "model_version": str(manifest.get("model_version", "qwen3-v0-90")),
            "schema_version": str(manifest.get("schema_version", "clinc150-cgid-90-20-20-20-v1")),
            "intent_count": len(intents),
            "ood_threshold": float(manifest.get("threshold", DEFAULT_V0_OOD_THRESHOLD)),
            "intents": intents,
        }

    manifest = json.loads(resolve_v6_manifest_path().read_text(encoding="utf-8"))
    base_intents = set(manifest["intent_to_domain"].keys())
    extras = [item for item in extra_learned_intents if item]
    all_intents = frozenset(base_intents | set(extras))
    if normalized == "v7_demo" or extras:
        return {
            "active_alias": "v7_demo",
            "model_version": "candidate-live-v7-demo",
            "schema_version": "schema-live-v7-demo",
            "intent_count": len(all_intents),
            "ood_threshold": float(manifest.get("threshold", DEFAULT_V6_OOD_THRESHOLD)),
            "intents": all_intents,
        }

    return {
        "active_alias": "v6",
        "model_version": str(manifest.get("model_version", "candidate-auto-807e6fe469bb45b3")),
        "schema_version": str(manifest.get("schema_version", "schema-auto-807e6fe469bb45b3")),
        "intent_count": len(base_intents),
        "ood_threshold": float(manifest.get("threshold", DEFAULT_V6_OOD_THRESHOLD)),
        "intents": frozenset(base_intents),
    }


def get_intent_domain(intent: str) -> str:
    if intent == "oos":
        return "out_of_scope"
    v6_manifest_path = resolve_v6_manifest_path()
    if v6_manifest_path.is_file():
        v6_map = json.loads(v6_manifest_path.read_text(encoding="utf-8")).get("intent_to_domain", {})
        if intent in v6_map and v6_map[intent] != "discovered":
            return str(v6_map[intent])
    registry = _load_label_registry()
    reg_map = registry.get("intent_to_domain", {})
    if intent in reg_map:
        return str(reg_map[intent])
    return "unknown"


def route_post_for_intent(intent: str, domain: str | None = None) -> str:
    resolved_domain = domain or get_intent_domain(intent)
    if intent in {"car_rental", "uber", "distance", "mpg", "traffic", "tire_change", "tire_pressure", "jump_start", "last_maintenance", "oil_change_how", "oil_change_when", "gas", "gas_type"}:
        return "post-mobility-car"
    if resolved_domain == "auto_and_commute":
        return "post-mobility-car"
    if resolved_domain == "kitchen_and_dining" or intent in {
        "accept_reservations",
        "cancel_reservation",
        "confirm_reservation",
        "restaurant_reservation",
        "restaurant_reviews",
        "restaurant_suggestion",
        "how_busy",
        "nutrition_info",
        "ingredients_list",
        "ingredient_substitution",
        "calories",
        "meal_suggestion",
    }:
        return "post-dining-fine"
    if resolved_domain in {"credit_cards", "banking", "home"} or intent in {
        "order",
        "order_status",
        "card_declined",
        "damaged_card",
        "report_lost_card",
        "report_fraud",
        "freeze_account",
        "balance",
        "bill_balance",
        "pay_bill",
        "rewards_balance",
        "redeem_rewards",
        "apr",
        "credit_limit",
        "transactions",
        "spending_history",
        "application_status",
        "routing",
        "international_fees",
        "transfer",
        "account_blocked",
        "bill_due",
        "credit_limit_change",
    }:
        return "post-payment-cards"
    if intent in {"book_hotel", "exchange_rate", "timezone"} or resolved_domain == "travel":
        return "post-travel-flights"
    return "post-travel-flights"


def decide_comment_action(
    *,
    predicted_intent: str,
    predicted_domain: str,
    is_ood: bool,
    detected_lang: str,
    original_text: str,
) -> ActionDecision:
    lang = "vi" if detected_lang == "vi" else "en"

    if is_ood or predicted_intent == "oos":
        return ActionDecision(
            action_type="OOD_BLOCK",
            reply_text=None,
            ticket_department="OOD_TRIAGE",
            ticket_priority=None,
            ticket_summary=None,
            out_of_policy=False,
        )

    if predicted_intent in URGENT_TICKET_RULES:
        department, priority = URGENT_TICKET_RULES[predicted_intent]
        reply = _BILINGUAL_REPLIES[predicted_intent][lang]
        summary = f"[{predicted_intent}] {original_text.strip()[:140]}"
        return ActionDecision(
            action_type="URGENT_TICKET",
            reply_text=reply,
            ticket_department=department,
            ticket_priority=priority,
            ticket_summary=summary,
            out_of_policy=False,
        )

    if predicted_intent in _BILINGUAL_REPLIES:
        return ActionDecision(
            action_type="AUTO_REPLY",
            reply_text=_BILINGUAL_REPLIES[predicted_intent][lang],
            out_of_policy=False,
        )

    if predicted_intent in CORE_COMMERCE_INTENTS:
        label_pretty = predicted_intent.replace("_", " ")
        if lang == "vi":
            reply = (
                f"Yêu cầu của bạn liên quan đến '{label_pretty}' đã được tiếp nhận. "
                "Vui lòng kiểm tra mục chi tiết dịch vụ tương ứng hoặc liên hệ tổng đài 1900-LUMA để được hỗ trợ thêm."
            )
        else:
            reply = (
                f"Your '{label_pretty}' request has been received. Please check the matching service panel "
                "in your Luma account for full details."
            )
        return ActionDecision(
            action_type="AUTO_REPLY",
            reply_text=reply,
            out_of_policy=False,
        )

    # Non-commercial CLINC150 domain (e.g. weather, calculator, pto_request, alarm, time):
    # handled gracefully under Out-of-Policy guidance without toy forms.
    if lang == "vi":
        out_of_policy_reply = (
            f"Lưu ý phạm vi dịch vụ (Out-of-Policy · {predicted_intent}): Luma Travel & Dining hiện chỉ hỗ trợ "
            "vé máy bay, thuê xe, đặt bàn nhà hàng và thanh toán thẻ; yêu cầu này không tạo thao tác ngoài nghiệp vụ."
        )
    else:
        out_of_policy_reply = (
            f"Out-of-Policy notice ({predicted_intent}): Luma Travel & Dining focuses on flights, car rentals, "
            "dining reservations, and card checkout; no commercial action was triggered."
        )
    return ActionDecision(
        action_type="AUTO_REPLY",
        reply_text=out_of_policy_reply,
        out_of_policy=True,
    )
