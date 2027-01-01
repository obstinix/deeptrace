from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

log = logging.getLogger(__name__)

OnFinish = Callable[[str, dict[str, Any]], None]


class ExplainCache:
    def __init__(self, max_workers: int = 2, ttl_seconds: int = 300):
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._jobs: dict[str, dict[str, Any]] = {}
        self._futures: dict[str, Future[None]] = {}
        self._on_finish: dict[str, OnFinish] = {}
        self._lock = threading.Lock()
        self._ttl = ttl_seconds

    def submit(self, fn: Callable[[], Any], owner: str | None = None, on_finish: OnFinish | None = None) -> str:
        job_id = str(uuid.uuid4())
        with self._lock:
            self._evict()
            self._jobs[job_id] = {"job_id": job_id, "status": "pending", "submitted": time.time(), "completed": None,
                                  "result": None, "error": None, "owner": owner}
            if on_finish:
                self._on_finish[job_id] = on_finish
            self._futures[job_id] = self._executor.submit(self._run, job_id, fn)
        return job_id

    def _run(self, job_id: str, fn: Callable[[], Any]) -> None:
        with self._lock:
            if self._jobs[job_id]["status"] != "pending":
                return
            self._jobs[job_id]["status"] = "running"
        try:
            result = fn()
        except Exception as error:
            log.warning("explanation %s failed", job_id, exc_info=error)
            self._finish(job_id, "error", error="The explanation could not be made because of a problem on the server.")
        else:
            self._finish(job_id, "done", result=result)

    def _finish(self, job_id: str, status: str, **values: Any) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["completed"] is not None:
                return False
            job.update(status=status, completed=time.time(), **values)
            self._futures.pop(job_id, None)
            on_finish = self._on_finish.pop(job_id, None)
            finished = dict(job)
        if on_finish:
            try:
                on_finish(job_id, finished)
            except Exception:
                log.exception("the notification for explanation %s failed", job_id)
        return True

    def _evict(self) -> None:
        oldest = time.time() - self._ttl
        for job_id in [name for name, job in self._jobs.items() if job["completed"] and job["completed"] < oldest]:
            del self._jobs[job_id]

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._evict()
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def cancel(self, job_id: str) -> bool:
        future = self._futures.get(job_id)
        if future:
            future.cancel()
        return self._finish(job_id, "cancelled")

    def active_count(self, owner: str) -> int:
        with self._lock:
            return sum(job["owner"] == owner and job["completed"] is None for job in self._jobs.values())

    def pending_count(self) -> int:
        with self._lock:
            return sum(job["status"] == "pending" for job in self._jobs.values())

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
