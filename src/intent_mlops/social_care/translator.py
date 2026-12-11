from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from intent_mlops.social_care.store import SocialCareStore

VIETNAMESE_CHARS_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)

UNACCENTED_VI_HINTS: tuple[str, ...] = (
    "toi muon",
    "toi bi",
    "toi can",
    "cho toi",
    "dat ban",
    "dat phong",
    "khach san",
    "hanh ly",
    "xach tay",
    "ve may bay",
    "chuyen bay",
    "nha hang",
    "don hang",
    "kiem tra",
    "the bi",
    "tai khoan",
    "chuyen khoan",
    "ty gia",
    "bao nhieu",
    "o dau",
    "khong duoc",
    "cam on",
    "xin chao",
)

# Exact/substring normalized Vietnamese -> clean English intents for zero-dependency offline fallback.
_PHRASEBOOK_PATTERNS: tuple[tuple[tuple[str, ...], str], ...] = (
    # Hotel cancellation must match before generic hotel booking keywords
    (("huy dat phong", "huy phong", "huy khach san"), "I need to cancel my reservation for the hotel"),
    # OOD / Emerging intents (must match accurately in offline mode and score cleanly OOD on Modal V6)
    (
        ("dat phong khach san", "khach san", "dat khach san", "phong khach san"),
        "Find me a hotel room with good reviews for my stay",
    ),
    (("ty gia", "doi tien", "ngoai te"), "What is the current currency exchange rate today?"),
    (("phi quoc te", "phi giao dich quoc te", "phi chuyen doi ngoai te"), "What are the international transaction fees on my card?"),
    (("chuyen khoan", "chuyen tien"), "I want to transfer money to another bank account"),
    (("tai khoan bi khoa", "khoa tai khoan ngung", "tai khoan cua toi bi khoa"), "My bank account has been blocked and I cannot log in"),
    (("xac nhan dat ban", "xac nhan lai dat ban"), "Can you confirm my restaurant reservation?"),
    (("bitcoin", "crypto", "tien ao", "coin", "airdrop", "nhan thuong ngay"), "Buy bitcoin crypto investment and claim instant airdrop rewards"),
    (("muon mua nha", "thoi tiet hom nay", "gia vang"), "Tell me something completely outside travel and dining"),
    # Urgent / Ticket intents
    (("mat hanh ly", "that lac hanh ly", "khong thay hanh ly"), "I lost my luggage at the airport"),
    (("canh bao chuyen bay", "canh bao du lich", "bao lu", "hoan chuyen do thoi tiet"), "Is there a travel alert affecting my trip?"),
    (("the bi tu choi", "tu choi thanh toan", "khong quet duoc the", "the thanh toan bi tu choi"), "My credit card was declined at checkout"),
    (("the bi hong", "the bi gay", "the hong", "the tray xuoc chip"), "My credit card is damaged and needs replacement"),
    (("mat the", "bi mat the", "roi mat the"), "I need to report my lost credit card immediately"),
    (("gian lan", "giao dich la", "bi tru tien la", "lua dao"), "I want to report unauthorized fraudulent transactions on my account"),
    (("dong bang tai khoan", "tam khoa tai khoan"), "Please freeze my bank account right now"),
    (("huy dat ban", "huy ban"), "I need to cancel my restaurant reservation tonight"),
    # Orders (match before generic flight keywords when text mentions "đơn hàng vé máy bay")
    (("trang thai don hang", "tinh trang don hang", "don hang cua toi", "kiem tra don hang"), "Check my order status please"),
    # Travel & Mobility
    (("hanh ly xach tay", "xach tay"), "How much carry on luggage am I allowed to bring on my flight?"),
    (("trang thai chuyen bay", "tinh trang chuyen bay", "chuyen bay co tre", "chuyen bay bi tre", "gio bay"), "What is the current flight status and is it delayed?"),
    (("dat ve may bay", "ve may bay", "dat chuyen bay"), "I want to book a flight"),
    (("thue xe", "xe tu lai"), "I would like a car rental at the airport"),
    (("goi y du lich", "du lich o dau", "diem du lich"), "Can you give me a travel suggestion for my vacation?"),
    (("visa", "thi thuc"), "Do I need an international visa for this destination?"),
    (("tiem chung", "vac xin", "vaccine"), "What vaccines do I need before traveling?"),
    (("o cam", "dau cam dien"), "What plug type do I need for power outlets there?"),
    (("thong bao du lich", "bao di nuoc ngoai"), "I want to submit a travel notification for using my card abroad"),
    (("dich cau nay", "tieng nhat noi sao", "noi tieng anh nhu the nao"), "How do you translate this phrase into another language?"),
    # Dining
    (("nhan dat ban", "co nhan dat ban"), "Does the restaurant accept reservations?"),
    (("dat ban", "giu ban", "dat nha hang"), "I would like to make a restaurant reservation for tonight"),
    (("danh gia nha hang", "review nha hang"), "What are the restaurant reviews like?"),
    (("goi y nha hang", "nha hang nao ngon", "tim nha hang", "nha hang gia tot"), "Can you give me a restaurant suggestion nearby?"),
    (("dong khach", "cho lau khong", "gio cao diem"), "How busy is the restaurant right now?"),
    (("dinh duong", "calo", "chat beo"), "Show me the nutrition info for this dish"),
    (("nguyen lieu", "thanh phan mon"), "What is the ingredients list for this dish?"),
    (("thay the nguyen lieu", "di ung sua", "khong an bo"), "Can I do an ingredient substitution for allergies?"),
    # Payment, Cards & Orders
    (("dat don", "mua goi"), "I want to place an order"),
    (("diem thuong", "tich diem"), "What is my rewards balance?"),
    (("doi diem", "su dung diem"), "How do I redeem rewards points?"),
    (("lai suat the", "apr"), "What is the apr on my credit card?"),
    (("han muc the", "han muc tin dung"), "What is my credit limit?"),
    (("so du", "con bao nhieu tien"), "What is my current account balance?"),
    (("sao ke", "hoa don the", "du no"), "What is my current bill balance?"),
    (("thanh toan hoa don", "tra no the"), "I want to pay my credit card bill"),
    (("lich su giao dich", "cac giao dich gan day"), "Show my recent transactions"),
    (("chi tieu", "lich su chi tieu"), "Show my spending history"),
    (("ho so dang ky the", "tinh trang mo the"), "What is my credit card application status?"),
    (("ma dinh tuyen", "routing number", "swift"), "What is the bank routing number?"),
    # Small talk
    (("xin chao", "chao ban", "hello"), "Hello there"),
    (("cam on", "thank"), "Thank you very much for your help"),
    (("tam biet", "bye"), "Goodbye and see you later"),
    (("ban la ai", "ban la bot", "nguoi may"), "Are you a bot?"),
    (("ai tao ra ban",), "Who made you?"),
    (("hoi gi duoc", "ban lam duoc gi"), "What can I ask you?"),
)

_WORD_GLOSSARY: dict[str, str] = {
    "toi": "I",
    "minh": "I",
    "muon": "want to",
    "can": "need",
    "kiem": "check",
    "tra": "check",
    "dat": "book",
    "phong": "room",
    "khach": "guest",
    "san": "hotel",
    "ban": "table",
    "ve": "ticket",
    "may": "plane",
    "bay": "flight",
    "hanh": "luggage",
    "ly": "baggage",
    "xach": "carry",
    "tay": "on",
    "the": "card",
    "thanh": "pay",
    "toan": "checkout",
    "don": "order",
    "hang": "status",
    "huy": "cancel",
    "mat": "lost",
    "hong": "damaged",
    "tu": "declined",
    "choi": "declined",
    "nha": "restaurant",
    "xe": "car",
    "thue": "rent",
    "tien": "money",
    "phi": "fee",
    "quoc": "international",
    "te": "international",
    "tai": "account",
    "khoan": "account",
    "khoa": "blocked",
    "chuyen": "transfer",
    "gia": "rate",
    "bao": "how",
    "nhieu": "much",
}


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def detect_language(text: str) -> str:
    """Fast deterministic language detector returning 'vi' or 'en'."""
    cleaned = text.strip()
    if not cleaned:
        return "en"
    if VIETNAMESE_CHARS_RE.search(cleaned):
        return "vi"
    lowered = cleaned.lower()
    if any(hint in lowered for hint in UNACCENTED_VI_HINTS):
        return "vi"
    return "en"


def _source_hash(text: str, source_lang: str) -> str:
    canonical = f"{source_lang}:{' '.join(text.strip().split())}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _offline_translate_vi_to_en(text: str) -> str:
    ascii_lower = " ".join(_strip_accents(text).lower().split())
    for patterns, english_template in _PHRASEBOOK_PATTERNS:
        if any(pat in ascii_lower for pat in patterns):
            return english_template

    tokens = re.findall(r"[a-z0-9]+", ascii_lower)
    mapped = [_WORD_GLOSSARY.get(tok, tok) for tok in tokens]
    translated = " ".join(mapped).strip()
    return translated if translated else text.strip()


@dataclass(frozen=True)
class TranslationResult:
    original_text: str
    detected_lang: str
    normalized_en_text: str
    provider: str  # 'direct_en' | 'cache' | 'gemini' | 'openai' | 'google_gtx' | 'offline_phrasebook'
    cached: bool = False


class SocialCareTranslator:
    """Zero-bloat cross-lingual VI->EN adapter with SQLite cache and offline fallback."""

    def __init__(
        self,
        *,
        store: SocialCareStore | None = None,
        timeout_seconds: float = 3.0,
        enable_online: bool = True,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.store = store
        self.timeout_seconds = timeout_seconds
        self.enable_online = enable_online
        self._http_client = http_client

    def translate(self, text: str) -> TranslationResult:
        original = text.strip()
        lang = detect_language(original)
        if lang == "en":
            return TranslationResult(
                original_text=original,
                detected_lang="en",
                normalized_en_text=original,
                provider="direct_en",
                cached=False,
            )

        key = _source_hash(original, "vi")
        if self.store is not None:
            cached = self.store.get_cached_translation(key)
            if cached is not None:
                return TranslationResult(
                    original_text=original,
                    detected_lang="vi",
                    normalized_en_text=cached["translated_en"],
                    provider="cache",
                    cached=True,
                )

        if self.enable_online:
            online_result = self._try_online_translate(original)
            if online_result is not None:
                translated_en, provider = online_result
                if self.store is not None:
                    self.store.put_cached_translation(
                        source_hash=key,
                        source_lang="vi",
                        source_text=original,
                        translated_en=translated_en,
                        provider=provider,
                    )
                return TranslationResult(
                    original_text=original,
                    detected_lang="vi",
                    normalized_en_text=translated_en,
                    provider=provider,
                    cached=False,
                )

        offline_en = _offline_translate_vi_to_en(original)
        return TranslationResult(
            original_text=original,
            detected_lang="vi",
            normalized_en_text=offline_en,
            provider="offline_phrasebook",
            cached=False,
        )

    def _get_client(self) -> tuple[httpx.Client, bool]:
        if self._http_client is not None:
            return self._http_client, False
        return httpx.Client(timeout=self.timeout_seconds), True

    def _try_online_translate(self, text: str) -> tuple[str, str] | None:
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        client, should_close = self._get_client()
        providers: list[tuple[str, Any]] = []
        if gemini_key:
            providers.append(("gemini", lambda: self._call_gemini(client, text, gemini_key)))
        if openai_key:
            providers.append(("openai", lambda: self._call_openai(client, text, openai_key)))
        providers.append(("google_gtx", lambda: self._call_google_gtx(client, text)))
        try:
            for provider_name, fn in providers:
                try:
                    translated = fn()
                    if translated:
                        return translated, provider_name
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    continue
        finally:
            if should_close:
                client.close()
        return None

    def _call_gemini(self, client: httpx.Client, text: str, api_key: str) -> str | None:
        gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite").strip() or "gemini-2.5-flash-lite"
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{gemini_model}:generateContent?key={api_key}"
        )
        payload = {
            "generationConfig": {"temperature": 0.0},
            "contents": [
                {
                    "parts": [
                        {
                            "text": (
                                "Translate this Vietnamese customer comment into concise natural English "
                                "for intent classification. Return only the English translation:\n"
                                f"{text}"
                            )
                        }
                    ]
                }
            ],
        }
        resp = client.post(url, json=payload, timeout=self.timeout_seconds)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts", [])
        if not parts:
            return None
        translated = str(parts[0].get("text", "")).strip()
        return translated or None

    def _call_openai(self, client: httpx.Client, text: str, api_key: str) -> str | None:
        openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        resp = client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": openai_model,
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Translate the user's Vietnamese customer comment into concise natural English. "
                            "Return only the translation."
                        ),
                    },
                    {"role": "user", "content": text},
                ],
            },
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            return None
        translated = str(choices[0].get("message", {}).get("content", "")).strip()
        return translated or None

    def _call_google_gtx(self, client: httpx.Client, text: str) -> str | None:
        resp = client.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "vi", "tl": "en", "dt": "t", "q": text},
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list) or not data or not isinstance(data[0], list):
            return None
        chunks = [str(segment[0]) for segment in data[0] if isinstance(segment, list) and segment]
        translated = "".join(chunks).strip()
        return translated or None
