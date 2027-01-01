from __future__ import annotations

import os

DEFAULT_URL = "redis://localhost:6379/0"


def clean_redis_url(value: str | None) -> str:
    text = (value or "").strip()
    if not text:
        return ""
    wants_tls = "--tls" in text or "upstash.io" in text
    for scheme in ("rediss://", "redis://"):
        if scheme in text:
            text = text[text.find(scheme):]
            break
    text = text.split()[0]
    if wants_tls and text.startswith("redis://"):
        text = "rediss://" + text.removeprefix("redis://")
    if text.startswith("rediss://") and "ssl_cert_reqs=" not in text:
        text += ("&" if "?" in text else "?") + "ssl_cert_reqs=required"
    return text


def broker_url() -> str:
    return clean_redis_url(os.environ.get("CELERY_BROKER_URL")) or DEFAULT_URL


def with_database(url: str, number: int) -> str:
    address, _, query = url.partition("?")
    scheme, _, rest = address.partition("://")
    host = rest.split("/", 1)[0]
    return f"{scheme}://{host}/{number}" + (f"?{query}" if query else "")
