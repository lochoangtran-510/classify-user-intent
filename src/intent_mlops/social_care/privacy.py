from __future__ import annotations

import re

# Ordered from most specific to broadest to avoid overlapping partial replacements.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b|\b\d{13,19}\b")
_VN_PHONE_RE = re.compile(r"(?<!\d)(?:\+84|84|0)(?:3|5|7|8|9)(?:[ .-]?\d){8}(?!\d)")
_INTL_PHONE_RE = re.compile(r"(?<!\d)\+\d{1,3}[ .-]\d{2,4}[ .-]\d{3,4}(?:[ .-]\d{2,4})?(?!\d)")
_ACCOUNT_RE = re.compile(r"\b\d{8,14}\b")


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Replace personal identifiers with safe placeholders before HITL/training storage."""
    redacted = str(text)
    found: list[str] = []

    if _EMAIL_RE.search(redacted):
        redacted = _EMAIL_RE.sub("<EMAIL>", redacted)
        found.append("email")

    if _CARD_RE.search(redacted):
        redacted = _CARD_RE.sub("<CARD_NO>", redacted)
        found.append("card_number")

    if _VN_PHONE_RE.search(redacted) or _INTL_PHONE_RE.search(redacted):
        redacted = _VN_PHONE_RE.sub("<PHONE>", redacted)
        redacted = _INTL_PHONE_RE.sub("<PHONE>", redacted)
        found.append("phone")

    if _ACCOUNT_RE.search(redacted):
        redacted = _ACCOUNT_RE.sub("<ACCOUNT_ID>", redacted)
        found.append("account_id")

    return redacted, found


def has_unredacted_pii(text: str) -> bool:
    """Return True if raw PII patterns still appear in text."""
    _, found = redact_pii(text)
    return bool(found)
