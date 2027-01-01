from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Any

import redis

from worker import events
from worker.redis_url import broker_url

log = logging.getLogger("deeptrace.worker")

REDIS_URL = broker_url()
JOB_TTL_SECONDS = int(os.environ.get("DEEPTRACE_JOB_TTL", "86400"))
TERMINAL = ("done", "error", "cancelled")

_KEY_META = "deeptrace:job:{job_id}:meta"
_KEY_PROGRESS = "deeptrace:job:{job_id}:progress"
_KEY_RESULT = "deeptrace:job:{job_id}:result"
_KEY_FINAL = "deeptrace:job:{job_id}:final"
_KEY_JOBS = "deeptrace:jobs"


def _r() -> redis.Redis:
    return redis.Redis.from_url(REDIS_URL, decode_responses=True)


def create_job(filename: str, model: str, file_size: int, options: dict[str, Any] | None = None) -> str:
    job_id = str(uuid.uuid4())
    now = time.time()
    meta = {
        "job_id": job_id, "status": "pending", "submitted": now, "filename": filename, "file_size": file_size,
        "model": model, "options": options or {}, "celery_id": None,
    }
    pipe = _r().pipeline()
    pipe.set(_KEY_META.format(job_id=job_id), json.dumps(meta), ex=JOB_TTL_SECONDS)
    pipe.zadd(_KEY_JOBS, {job_id: now})
    pipe.zremrangebyscore(_KEY_JOBS, 0, now - JOB_TTL_SECONDS)
    pipe.expire(_KEY_JOBS, JOB_TTL_SECONDS)
    pipe.execute()
    return job_id


def _change_meta(client: redis.Redis, job_id: str, **changes: Any) -> dict[str, Any] | None:
    key = _KEY_META.format(job_id=job_id)
    raw = client.get(key)
    if not raw:
        return None
    meta = {**json.loads(raw), **changes}
    client.set(key, json.dumps(meta), ex=JOB_TTL_SECONDS)
    return meta


def set_celery_id(job_id: str, celery_task_id: str) -> None:
    _change_meta(_r(), job_id, celery_id=celery_task_id)


def set_running(job_id: str) -> None:
    client = _r()
    if client.get(_KEY_FINAL.format(job_id=job_id)) is None:
        _change_meta(client, job_id, status="running")


def is_cancelled(job_id: str) -> bool:
    return _r().get(_KEY_FINAL.format(job_id=job_id)) == "cancelled"


def _finish(job_id: str, status: str, result: dict[str, Any] | None = None, error: str | None = None) -> bool:
    client = _r()
    if not client.set(_KEY_FINAL.format(job_id=job_id), status, nx=True, ex=JOB_TTL_SECONDS):
        return False
    answer = {"error": error} if error else result
    if answer is not None:
        client.set(_KEY_RESULT.format(job_id=job_id), json.dumps(answer), ex=JOB_TTL_SECONDS)
    meta = _change_meta(client, job_id, status=status, completed=time.time())
    owner = ((meta or {}).get("options") or {}).get("submitted_by")
    if owner:
        try:
            events.publish(client, events.job_event(job_id, "video", status, owner, result, error))
        except redis.RedisError:
            log.exception("job %s ended, but its webhook event was lost", job_id)
    return True


def set_result(job_id: str, result: dict[str, Any]) -> bool:
    return _finish(job_id, "done", result=result)


def set_error(job_id: str, error: str) -> bool:
    return _finish(job_id, "error", error=error)


def set_cancelled(job_id: str) -> bool:
    return _finish(job_id, "cancelled")


def push_progress(job_id: str, event: dict[str, Any]) -> None:
    client = _r()
    key = _KEY_PROGRESS.format(job_id=job_id)
    client.lpush(key, json.dumps({**event, "ts": time.time()}))
    client.expire(key, JOB_TTL_SECONDS)


def get_job(job_id: str) -> dict[str, Any] | None:
    client = _r()
    raw = client.get(_KEY_META.format(job_id=job_id))
    if raw is None:
        return None
    meta = json.loads(raw)
    progress = [json.loads(event) for event in client.lrange(_KEY_PROGRESS.format(job_id=job_id), 0, 49) or []]
    result = client.get(_KEY_RESULT.format(job_id=job_id))
    options = meta.get("options") or {}
    return {
        "job_id": job_id,
        "status": meta.get("status"),
        "submitted": meta.get("submitted"),
        "completed": meta.get("completed"),
        "filename": meta.get("filename"),
        "file_size": meta.get("file_size"),
        "model": meta.get("model"),
        "celery_id": meta.get("celery_id"),
        "submitted_by": options.get("submitted_by"),
        "video_path": options.get("video_path"),
        "progress": progress,
        "result": json.loads(result) if result else None,
    }


def list_jobs(limit: int = 20, submitted_by: str | None = None) -> list[dict[str, Any]]:
    client = _r()
    jobs: list[dict[str, Any]] = []
    for job_id in client.zrevrange(_KEY_JOBS, 0, -1):
        raw = client.get(_KEY_META.format(job_id=job_id))
        if not raw:
            continue
        meta = json.loads(raw)
        if submitted_by is not None and (meta.get("options") or {}).get("submitted_by") != submitted_by:
            continue
        jobs.append({name: meta.get(name) for name in ("job_id", "status", "submitted", "filename", "model")})
        if len(jobs) == limit:
            break
    return jobs


def count_active(submitted_by: str) -> int:
    return sum(job["status"] not in TERMINAL for job in list_jobs(limit=1000, submitted_by=submitted_by))
