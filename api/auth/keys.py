from __future__ import annotations

import os
import secrets
import time
import uuid
from datetime import UTC
from pathlib import Path
from typing import Any

import aiosqlite
import bcrypt

DB_PATH = os.environ.get("DEEPTRACE_DB_PATH", "data/deeptrace.db")

KEY_PREFIX_LEN = 8
KEY_BYTES      = 16


def _generate_raw_key() -> str:
    return "dt_" + secrets.token_hex(KEY_BYTES)


def _hash_key(raw_key: str) -> str:
    return bcrypt.hashpw(raw_key.encode(), bcrypt.gensalt(rounds=12)).decode()


def _verify_key(raw_key: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(raw_key.encode(), hashed.encode())
    except Exception:
        return False


class AsyncDBContext:
    def __init__(self, db_path):
        self.db_path = db_path
        self.db = None

    def __await__(self):
        async def _async_init():
            return self
        return _async_init().__await__()

    async def __aenter__(self):
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = await aiosqlite.connect(self.db_path)
        self.db.row_factory = aiosqlite.Row
        await self.db.execute("PRAGMA journal_mode=WAL")
        await self.db.execute("PRAGMA foreign_keys=ON")
        return self.db

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.db:
            await self.db.close()


def _get_db() -> AsyncDBContext:
    return AsyncDBContext(DB_PATH)


async def init_db() -> None:
    async with await _get_db() as db:
        await db.executescript("""
            CREATE TABLE IF NOT EXISTS api_keys (
                id          TEXT PRIMARY KEY,
                name        TEXT NOT NULL,
                key_hash    TEXT NOT NULL,
                key_prefix  TEXT NOT NULL,
                tier        TEXT NOT NULL DEFAULT 'free',
                created_at  REAL NOT NULL,
                last_seen   REAL,
                is_active   INTEGER NOT NULL DEFAULT 1,
                created_by  TEXT,
                notes       TEXT
            );

            CREATE TABLE IF NOT EXISTS key_usage (
                key_id      TEXT NOT NULL,
                date        TEXT NOT NULL,
                endpoint    TEXT NOT NULL,
                requests    INTEGER NOT NULL DEFAULT 0,
                bytes_in    INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (key_id, date, endpoint)
            );

            CREATE INDEX IF NOT EXISTS idx_key_usage_key_id
                ON key_usage (key_id);
        """)
        await db.commit()


async def create_key(
    name:       str,
    tier:       str = "free",
    created_by: str | None = None,
    notes:      str = "",
) -> dict[str, Any]:
    raw_key    = _generate_raw_key()
    key_id     = str(uuid.uuid4())
    key_hash   = _hash_key(raw_key)
    key_prefix = raw_key[3 : 3 + KEY_PREFIX_LEN]
    now        = time.time()

    async with await _get_db() as db:
        await db.execute(
            """INSERT INTO api_keys
               (id, name, key_hash, key_prefix, tier, created_at, created_by, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (key_id, name, key_hash, key_prefix, tier, now, created_by, notes),
        )
        await db.commit()

    return {
        "id":         key_id,
        "name":       name,
        "raw_key":    raw_key,
        "key_prefix": key_prefix,
        "tier":       tier,
        "created_at": now,
        "created_by": created_by,
        "notes":      notes,
        "warning":    "Save this key now — it will not be shown again.",
    }


async def get_key_by_id(key_id: str) -> dict[str, Any] | None:
    async with await _get_db() as db:
        cursor = await db.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,))
        row = await cursor.fetchone()
    return dict(row) if row else None


async def list_keys(include_inactive: bool = False) -> list[dict[str, Any]]:
    async with await _get_db() as db:
        q   = "SELECT * FROM api_keys" + ("" if include_inactive else " WHERE is_active = 1")
        cur = await db.execute(q + " ORDER BY created_at DESC")
        rows = await cur.fetchall()
    return [
        {k: v for k, v in dict(row).items() if k != "key_hash"}
        for row in rows
    ]


async def revoke_key(key_id: str) -> bool:
    async with await _get_db() as db:
        cur = await db.execute(
            "UPDATE api_keys SET is_active = 0 WHERE id = ?", (key_id,)
        )
        await db.commit()
    return cur.rowcount > 0


async def update_last_seen(key_id: str) -> None:
    async with await _get_db() as db:
        await db.execute(
            "UPDATE api_keys SET last_seen = ? WHERE id = ?",
            (time.time(), key_id),
        )
        await db.commit()


async def record_usage(
    key_id:   str,
    endpoint: str,
    bytes_in: int = 0,
) -> None:
    from datetime import datetime
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    async with await _get_db() as db:
        await db.execute(
            """INSERT INTO key_usage (key_id, date, endpoint, requests, bytes_in)
               VALUES (?, ?, ?, 1, ?)
               ON CONFLICT (key_id, date, endpoint)
               DO UPDATE SET
                 requests = requests + 1,
                 bytes_in = bytes_in + excluded.bytes_in""",
            (key_id, today, endpoint, bytes_in),
        )
        await db.commit()


async def get_usage(key_id: str, days: int = 30) -> list[dict[str, Any]]:
    async with await _get_db() as db:
        cur = await db.execute(
            """SELECT date, endpoint, requests, bytes_in
               FROM key_usage
               WHERE key_id = ?
               ORDER BY date DESC, requests DESC
               LIMIT ?""",
            (key_id, days * 50),
        )
        rows = await cur.fetchall()
    return [dict(r) for r in rows]


async def validate_raw_key(raw_key: str) -> dict[str, Any] | None:
    async with await _get_db() as db:
        prefix = raw_key[3 : 3 + KEY_PREFIX_LEN] if raw_key.startswith("dt_") else ""
        cur    = await db.execute(
            "SELECT * FROM api_keys WHERE key_prefix = ? AND is_active = 1",
            (prefix,),
        )
        rows = await cur.fetchall()

    for row in rows:
        d = dict(row)
        if _verify_key(raw_key, d["key_hash"]):
            return {k: v for k, v in d.items() if k != "key_hash"}

    return None
