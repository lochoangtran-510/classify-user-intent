"""Shared errors and key validation for durable prediction requests."""

import re


class IdempotencyConflict(ValueError):
    """A request key was reused for a different payload."""


class PredictionInProgress(RuntimeError):
    """A different worker owns this request; retry with the same key later."""


def validate_idempotency_key(key: str) -> None:
    if re.fullmatch(r"[!-~]{1,128}", key) is None:
        raise ValueError("Idempotency-Key must contain 1-128 visible ASCII characters")
