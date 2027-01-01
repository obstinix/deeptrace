from __future__ import annotations

import json
import time
import uuid
from typing import Any

JOB_EVENTS = ("job.completed", "job.failed", "job.cancelled")
TEST_EVENT = "webhook.test"
EVENT_OF_STATUS = {"done": "job.completed", "error": "job.failed", "cancelled": "job.cancelled"}

QUEUE = "deeptrace:webhooks:events"
IN_PROGRESS = "deeptrace:webhooks:events:in_progress"

SUMMARY_FIELDS = ("prediction", "outcome", "p_fake", "confidence", "architecture", "elapsed_sec")


def job_event(job_id: str, kind: str, status: str, owner: str, result: dict[str, Any] | None = None,
              error: str | None = None) -> dict[str, Any]:
    poll = f"/api/jobs/{job_id}" if kind == "video" else f"/api/explain/{job_id}"
    data: dict[str, Any] = {"job_id": job_id, "kind": kind, "status": status, "poll_url": poll}
    summary = {name: result[name] for name in SUMMARY_FIELDS if result and name in result}
    if summary:
        data["result"] = summary
    if error:
        data["error"] = error
    return {"owner": owner, "body": {
        "id": f"evt_{uuid.uuid4().hex}", "type": EVENT_OF_STATUS[status], "created": int(time.time()), "data": data}}


def test_event(webhook_id: str, owner: str) -> dict[str, Any]:
    return {"owner": owner, "body": {
        "id": f"evt_{uuid.uuid4().hex}", "type": TEST_EVENT, "created": int(time.time()),
        "data": {"webhook_id": webhook_id, "message": "This is a test delivery from DeepTrace."}}}


def publish(client: Any, event: dict[str, Any]) -> None:
    client.lpush(QUEUE, json.dumps(event))


def take(client: Any, wait_seconds: int) -> str | None:
    return client.blmove(QUEUE, IN_PROGRESS, wait_seconds, "RIGHT", "LEFT")


def acknowledge(client: Any, raw: str) -> None:
    client.lrem(IN_PROGRESS, 1, raw)


def recover(client: Any) -> None:
    while client.lmove(IN_PROGRESS, QUEUE, "RIGHT", "RIGHT"):
        pass
