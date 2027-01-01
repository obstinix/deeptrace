from __future__ import annotations

from typing import Any

from worker.storage import is_cancelled, push_progress, set_running


class JobCancelled(Exception):
    pass


class ProgressReporter:
    def __init__(self, job_id: str):
        self.job_id = job_id
        self._last: tuple[str, int] | None = None

    def update(self, stage: str, pct: int, message: str = "", data: dict[str, Any] | None = None) -> None:
        if stage != "error" and is_cancelled(self.job_id):
            raise JobCancelled(self.job_id)
        pct = max(0, min(100, pct))
        if self._last == (stage, pct):
            return
        if self._last is None:
            set_running(self.job_id)
        self._last = (stage, pct)
        push_progress(self.job_id, {"stage": stage, "pct": pct, "message": message, **({"data": data} if data else {})})
