from __future__ import annotations

import hashlib
import hmac
import time

EVENT_HEADER = "X-DeepTrace-Event"
DELIVERY_HEADER = "X-DeepTrace-Delivery"
TIMESTAMP_HEADER = "X-DeepTrace-Timestamp"
SIGNATURE_HEADER = "X-DeepTrace-Signature"
TOLERANCE_SECONDS = 300


def sign(secret: str, timestamp: int | str, body: bytes) -> str:
    message = f"{timestamp}.".encode() + body
    return "sha256=" + hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()


def verify(secret: str, timestamp: str, body: bytes, signature: str,
           tolerance: int = TOLERANCE_SECONDS, now: float | None = None) -> bool:
    if not timestamp.isascii() or not timestamp.isdigit():
        return False
    if abs((time.time() if now is None else now) - int(timestamp)) > tolerance:
        return False
    return hmac.compare_digest(sign(secret, timestamp, body).encode(), signature.encode())


def headers(secret: str, event: str, delivery_id: str, body: bytes, timestamp: int) -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "User-Agent": "DeepTrace-Webhooks/1",
        EVENT_HEADER: event,
        DELIVERY_HEADER: delivery_id,
        TIMESTAMP_HEADER: str(timestamp),
        SIGNATURE_HEADER: sign(secret, timestamp, body),
    }
