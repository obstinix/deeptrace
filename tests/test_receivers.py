from __future__ import annotations

import json
import runpy
import time
from pathlib import Path

from api.webhooks import signing
from fastapi.testclient import TestClient

RECEIVER = Path(__file__).parents[1] / "site" / "src" / "receivers" / "fastapi.py"


def test_the_documented_fastapi_receiver(monkeypatch, capsys):
    monkeypatch.setenv("DEEPTRACE_WEBHOOK_SECRET", "whsec_test")
    client = TestClient(runpy.run_path(str(RECEIVER))["app"])
    body = json.dumps({"type": "job.completed", "data": {"job_id": "1"}}).encode()
    now = int(time.time())
    good = signing.headers("whsec_test", "job.completed", "dlv_1", body, now)
    for _ in range(2):
        assert client.post("/hooks/deeptrace", content=body, headers=good).status_code == 200
    assert capsys.readouterr().out.count("job.completed") == 1
    assert client.post("/hooks/deeptrace", content=body + b" ", headers=good).status_code == 401
    assert client.post("/hooks/deeptrace", content=body).status_code == 401
    old = signing.headers("whsec_test", "job.completed", "dlv_2", body, now - 1000)
    assert client.post("/hooks/deeptrace", content=body, headers=old).status_code == 401
