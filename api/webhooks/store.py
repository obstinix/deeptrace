from __future__ import annotations

import json
import os
import secrets
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from api.auth import keys
from api.webhooks.sending import Attempt

KEY_SETTING = "DEEPTRACE_WEBHOOK_KEY"
RETRY_DELAYS = (10, 60, 300, 1800, 7200)
LEASE_SECONDS = 60
KEEP_SECONDS = 30 * 86400
MAX_PER_KEY = 10

SCHEMA = """
CREATE TABLE IF NOT EXISTS webhooks (
    id TEXT PRIMARY KEY,
    key_id TEXT NOT NULL,
    url TEXT NOT NULL,
    events TEXT NOT NULL,
    description TEXT NOT NULL,
    secret BLOB NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_webhooks_key ON webhooks (key_id);
CREATE TABLE IF NOT EXISTS webhook_deliveries (
    id TEXT PRIMARY KEY,
    webhook_id TEXT NOT NULL REFERENCES webhooks (id) ON DELETE CASCADE,
    event_id TEXT NOT NULL,
    event TEXT NOT NULL,
    body TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    next_attempt_at REAL,
    lease_until REAL NOT NULL DEFAULT 0,
    UNIQUE (webhook_id, event_id)
);
CREATE INDEX IF NOT EXISTS idx_webhook_deliveries_due ON webhook_deliveries (status, next_attempt_at);
CREATE TABLE IF NOT EXISTS webhook_attempts (
    delivery_id TEXT NOT NULL REFERENCES webhook_deliveries (id) ON DELETE CASCADE,
    number INTEGER NOT NULL,
    at REAL NOT NULL,
    status_code INTEGER,
    error TEXT,
    duration_ms INTEGER NOT NULL,
    PRIMARY KEY (delivery_id, number)
);
"""


class NotConfigured(RuntimeError):
    pass


class TooMany(RuntimeError):
    pass


@contextmanager
def database() -> Iterator[sqlite3.Connection]:
    Path(keys.DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(keys.DB_PATH, timeout=10, isolation_level=None)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        yield connection
    finally:
        connection.close()


def init() -> None:
    with database() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)


def cipher() -> Fernet:
    key = os.environ.get(KEY_SETTING, "").strip()
    try:
        return Fernet(key)
    except ValueError:
        raise NotConfigured(f"{KEY_SETTING} is missing or not valid.") from None


def public(row: sqlite3.Row) -> dict[str, Any]:
    return {"id": row["id"], "url": row["url"], "events": json.loads(row["events"]),
            "description": row["description"], "created_at": row["created_at"]}


def create(key_id: str, url: str, events: list[str], description: str) -> dict[str, Any]:
    secret = "whsec_" + secrets.token_hex(32)
    sealed = cipher().encrypt(secret.encode())
    webhook_id = f"wh_{uuid.uuid4().hex}"
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        count = db.execute("SELECT COUNT(*) FROM webhooks WHERE key_id = ?", (key_id,)).fetchone()[0]
        if count >= MAX_PER_KEY:
            db.execute("ROLLBACK")
            raise TooMany(f"A key can have at most {MAX_PER_KEY} webhooks.")
        db.execute("INSERT INTO webhooks VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (webhook_id, key_id, url, json.dumps(events), description, sealed, time.time()))
        db.execute("COMMIT")
        row = db.execute("SELECT * FROM webhooks WHERE id = ?", (webhook_id,)).fetchone()
    return {**public(row), "secret": secret}


def list_for(key_id: str) -> list[dict[str, Any]]:
    with database() as db:
        rows = db.execute("SELECT * FROM webhooks WHERE key_id = ? ORDER BY created_at DESC", (key_id,)).fetchall()
    return [public(row) for row in rows]


def exists(webhook_id: str, key_id: str) -> bool:
    with database() as db:
        return db.execute("SELECT 1 FROM webhooks WHERE id = ? AND key_id = ?", (webhook_id, key_id)).fetchone() is not None


def delete(webhook_id: str, key_id: str) -> bool:
    with database() as db:
        return db.execute("DELETE FROM webhooks WHERE id = ? AND key_id = ?", (webhook_id, key_id)).rowcount > 0


def queue(event: dict[str, Any], only: str | None = None) -> list[str]:
    body, now, queued = event["body"], time.time(), []
    with database() as db:
        rows = db.execute("""SELECT webhooks.id, webhooks.events FROM webhooks
                             JOIN api_keys ON api_keys.id = webhooks.key_id AND api_keys.is_active = 1
                             WHERE webhooks.key_id = ?""", (event["owner"],)).fetchall()
        for row in rows:
            wanted = row["id"] == only if only else body["type"] in json.loads(row["events"])
            if not wanted:
                continue
            delivery_id = f"dlv_{uuid.uuid4().hex}"
            added = db.execute("""INSERT OR IGNORE INTO webhook_deliveries
                                  (id, webhook_id, event_id, event, body, created_at, next_attempt_at)
                                  VALUES (?, ?, ?, ?, ?, ?, ?)""",
                               (delivery_id, row["id"], body["id"], body["type"],
                                json.dumps(body, separators=(",", ":")), now, now)).rowcount
            if added:
                queued.append(delivery_id)
    return queued


def claim(now: float) -> dict[str, Any] | None:
    with database() as db:
        row = db.execute("""UPDATE webhook_deliveries SET lease_until = ?
                            WHERE id = (SELECT d.id FROM webhook_deliveries d
                                        JOIN webhooks w ON w.id = d.webhook_id
                                        JOIN api_keys k ON k.id = w.key_id AND k.is_active = 1
                                        WHERE d.status = 'pending' AND d.next_attempt_at <= ? AND d.lease_until <= ?
                                        ORDER BY d.next_attempt_at LIMIT 1)
                            RETURNING id, webhook_id, event, body, attempts""", (now + LEASE_SECONDS, now, now)).fetchone()
        if row is None:
            return None
        webhook = db.execute("SELECT url, secret FROM webhooks WHERE id = ?", (row["webhook_id"],)).fetchone()
    return {**dict(row), "url": webhook["url"], "sealed_secret": webhook["secret"]} if webhook else None


def open_secret(sealed: bytes) -> str:
    try:
        return cipher().decrypt(sealed).decode()
    except InvalidToken:
        raise NotConfigured(f"{KEY_SETTING} has changed since this webhook was created.") from None


def record(delivery: dict[str, Any], attempt: Attempt, now: float) -> str:
    number = delivery["attempts"] + 1
    gives_up = attempt.final or number > len(RETRY_DELAYS)
    status = "delivered" if attempt.delivered else "failed" if gives_up else "pending"
    following = now + RETRY_DELAYS[number - 1] if status == "pending" else None
    with database() as db:
        if db.execute("""UPDATE webhook_deliveries SET status = ?, attempts = ?, next_attempt_at = ?, lease_until = 0
                         WHERE id = ?""", (status, number, following, delivery["id"])).rowcount:
            db.execute("INSERT OR REPLACE INTO webhook_attempts VALUES (?, ?, ?, ?, ?, ?)",
                       (delivery["id"], number, now, attempt.status_code, attempt.error, attempt.duration_ms))
    return status


def deliveries(webhook_id: str, limit: int) -> list[dict[str, Any]]:
    with database() as db:
        rows = db.execute("""SELECT id, event, status, created_at, next_attempt_at FROM webhook_deliveries
                             WHERE webhook_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?""", (webhook_id, limit)).fetchall()
        return [{**dict(row), "attempts": [dict(a) for a in db.execute(
            """SELECT number, at, status_code, error, duration_ms FROM webhook_attempts
               WHERE delivery_id = ? ORDER BY number""", (row["id"],))]} for row in rows]


def prune(now: float) -> None:
    with database() as db:
        db.execute("DELETE FROM webhook_deliveries WHERE created_at < ?", (now - KEEP_SECONDS,))
