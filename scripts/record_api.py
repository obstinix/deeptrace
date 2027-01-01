from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
OUT = ROOT / "site" / "src" / "data" / "responses.json"
SPEC = ROOT / "site" / "src" / "data" / "openapi.json"
FIXTURES = ROOT / "tests" / "fixtures"
WEIGHTS = ROOT / "checkpoints" / "ensemble" / "weights.json"
METHODS = ("get", "post", "delete")
SUCCESS_NOT_POSSIBLE = {"POST /api/predict/audio"}


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {name: redact(item) for name, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        if value.startswith("data:image/"):
            head, _, data = value.partition(",")
            return f"{head},{data[:16]}... ({len(data)} characters)"
        value = re.sub(r"dt_[0-9a-f]{32}", "dt_" + "x" * 32, value)
        value = re.sub(r"whsec_[0-9a-f]{64}", "whsec_" + "x" * 64, value)
    return value


class Receiver(ThreadingHTTPServer):
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        events = self.events

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"])).decode()
                events.append({"headers": {k: v for k, v in self.headers.items() if k.lower().startswith("x-deeptrace")}, "body": body})
                self.send_response(204)
                self.end_headers()

            def log_message(self, *args: object) -> None:
                return

        super().__init__(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server_port}/hooks/deeptrace"
        threading.Thread(target=self.serve_forever, daemon=True).start()


class Recorder:
    def __init__(self, url: str, key: str):
        self.client = httpx.Client(base_url=url, timeout=180)
        self.key = key
        self.cases: dict[str, list[dict[str, Any]]] = {}

    def call(self, method: str, route: str, expect: int, name: str, key: str | None = "", ids: dict[str, str] | None = None,
             **request: Any) -> Any:
        path = route.format(**(ids or {}))
        headers = {} if key is None else {"X-API-Key": key or self.key}
        started = time.perf_counter()
        answer = self.client.request(method, path, headers=headers, **request)
        duration = round((time.perf_counter() - started) * 1000)
        body = answer.json()
        if answer.status_code != expect:
            raise SystemExit(f"{method} {path}: expected {expect}, got {answer.status_code}: {json.dumps(redact(body))[:600]}")
        kept = {k: v for k, v in answer.headers.items() if k.startswith("x-ratelimit") or k in ("retry-after", "www-authenticate")}
        self.cases.setdefault(f"{method} {route}", []).append(
            {"name": name, "status": expect, "duration_ms": duration, "headers": kept, "body": redact(body)})
        print(f"{answer.status_code} {method} {path} ({duration} ms) {name}", flush=True)
        return body


def wait_until(check: Any, seconds: float, what: str) -> Any:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        with suppress(httpx.TransportError):
            found = check()
            if found:
                return found
        time.sleep(0.4)
    raise SystemExit(f"{what} did not happen within {seconds:.0f} s")


def upload(path: Path, kind: str) -> dict[str, Any]:
    return {"file": (path.name, path.read_bytes(), kind)}


def record(recorder: Recorder, receiver: Receiver, photo: Path, video: Path) -> dict[str, Any]:
    call = recorder.call
    picture, clip = upload(photo, "image/jpeg"), upload(video, "video/webm")
    group = upload(FIXTURES / "group_6face.jpg", "image/jpeg")
    nobody = upload(FIXTURES / "group_noface.jpg", "image/jpeg")
    missing = {"job_id": "00000000-0000-0000-0000-000000000000", "key_id": "unknown", "webhook_id": "wh_unknown"}

    call("GET", "/", 200, "Links", key=None)
    call("GET", "/api/health", 200, "Ready", key=None)
    call("GET", "/api/health", 422, "Unknown model", key=None, params={"model": "resnet18"})
    call("GET", "/api/config", 200, "Settings", key=None)

    free = call("POST", "/api/keys", 200, "New key", json={"name": "my app", "tier": "free"})
    call("POST", "/api/keys", 422, "Name missing", json={"tier": "free"})
    call("POST", "/api/keys", 403, "Not an admin", key=free["raw_key"], json={"name": "another"})
    call("GET", "/api/keys", 200, "All keys")
    call("GET", "/api/keys", 401, "No key", key=None)

    call("POST", "/api/predict/image", 200, "A face", files=picture)
    call("POST", "/api/predict/image", 422, "No face", files=nobody)
    call("POST", "/api/predict/image", 415, "Not a photo", files=clip)
    call("POST", "/api/predict/image", 401, "No key", key=None, files=picture)
    call("POST", "/api/predict/group", 200, "Six faces", files=group, params={"include_crops": "false"})
    call("POST", "/api/predict/group", 422, "Unknown strategy", files=group, params={"strategy": "best"})
    call("POST", "/api/predict/ensemble", 200, "All models", files=picture)
    call("POST", "/api/predict/ensemble", 403, "Free key", key=free["raw_key"], files=picture)
    call("POST", "/api/compare", 200, "Side by side", files=picture)
    call("POST", "/api/compare", 422, "No face", files=nobody)
    call("POST", "/api/predict/video/sync", 200, "Short video", files=clip, params={"sample_frames": 4})
    call("POST", "/api/predict/video/sync", 422, "Too many frames", files=clip, params={"sample_frames": 500})
    call("POST", "/api/predict/audio", 503, "No checkpoint", files={"file": ("voice.wav", b"RIFF", "audio/wav")})

    call("GET", "/api/models", 200, "All models")
    call("GET", "/api/models", 401, "No key", key=None)
    for route, body in (("/api/model/load", {"architecture": "efficientnet_b0"}), ("/api/model/reload", {"architecture": "efficientnet_b0"}),
                        ("/api/model/calibrate", {"architecture": "all"})):
        call("POST", route, 200, "Done", json=body)
        call("POST", route, 422, "Unknown model", json={"architecture": "resnet18"})
    call("POST", "/api/ensemble/reload", 404, "No weights file")
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    WEIGHTS.write_text(json.dumps({"strategy": "weighted_average", "weights": {"efficientnet_b0": 0.2, "efficientnet_b3": 0.3, "vit_b16": 0.5}}))
    try:
        call("POST", "/api/ensemble/reload", 200, "Your own weights")
    finally:
        WEIGHTS.unlink()

    hook = call("POST", "/api/webhooks", 201, "New webhook", json={"url": receiver.url, "description": "Job results"})
    call("POST", "/api/webhooks", 400, "Private address", json={"url": "https://192.168.0.10/hook"})
    call("GET", "/api/webhooks", 200, "Your webhooks")
    call("GET", "/api/webhooks", 401, "No key", key=None)
    ids = {"webhook_id": hook["id"]}
    call("POST", "/api/webhooks/{webhook_id}/test", 202, "Queued", ids=ids)
    call("POST", "/api/webhooks/{webhook_id}/test", 404, "Unknown id", ids=missing)
    wait_until(lambda: receiver.events, 20, "the test delivery")

    job = call("POST", "/api/predict/video", 200, "Accepted", files=clip, params={"sample_every_n_sec": 1})
    call("POST", "/api/predict/video", 415, "Not a video", files=picture)
    done = {"job_id": job["job_id"]}
    path, headers = f"/api/jobs/{job['job_id']}", {"X-API-Key": recorder.key}
    wait_until(lambda: recorder.client.get(path, headers=headers).json()["status"] in ("done", "error"), 180, "the video job")
    call("GET", "/api/jobs/{job_id}", 200, "Finished", ids=done)
    call("GET", "/api/jobs/{job_id}", 404, "Unknown id", ids=missing)
    call("GET", "/api/jobs", 200, "Your jobs")
    call("GET", "/api/jobs", 422, "Limit too high", params={"limit": 1000})
    second = call("POST", "/api/predict/video", 200, "Accepted again", files=clip, params={"sample_every_n_sec": 0.05, "model": "vit_b16"})
    call("POST", "/api/jobs/{job_id}/cancel", 200, "Cancelled", ids={"job_id": second["job_id"]})
    call("POST", "/api/jobs/{job_id}/cancel", 200, "Already over", ids=done)
    call("POST", "/api/jobs/{job_id}/cancel", 404, "Unknown id", ids=missing)

    asked = call("POST", "/api/explain", 200, "Accepted", files=picture, params={"method": "lime", "lime_samples": 60, "lime_segments": 20})
    call("POST", "/api/explain", 403, "Free key", key=free["raw_key"], files=picture)
    lime = {"job_id": asked["job_id"]}
    path_explain = f"/api/explain/{asked['job_id']}"
    wait_until(lambda: recorder.client.get(path_explain, headers=headers).json()["status"] in ("done", "error"), 180, "the explanation")
    explained = call("GET", "/api/explain/{job_id}", 200, "Finished", ids=lime)
    if explained["status"] != "done":
        raise SystemExit("the explanation failed")
    call("GET", "/api/explain/{job_id}", 404, "Unknown id", ids=missing)
    shap = call("POST", "/api/explain", 200, "SHAP", files=picture, params={"method": "shap", "shap_n_evals": 500})
    call("POST", "/api/explain/{job_id}/cancel", 200, "Cancelled", ids={"job_id": shap["job_id"]})
    call("POST", "/api/explain/{job_id}/cancel", 404, "Unknown id", ids=missing)

    wait_until(lambda: len(receiver.events) >= 5, 30, "the five deliveries")
    time.sleep(1)
    call("GET", "/api/webhooks/{webhook_id}/deliveries", 200, "Every attempt", ids=ids)
    call("GET", "/api/webhooks/{webhook_id}/deliveries", 404, "Unknown id", ids=missing)
    call("DELETE", "/api/webhooks/{webhook_id}", 200, "Deleted", ids=ids)
    call("DELETE", "/api/webhooks/{webhook_id}", 404, "Already gone", ids=ids)

    call("GET", "/api/keys/me/usage", 200, "Your requests")
    call("GET", "/api/keys/me/usage", 422, "Too many days", params={"days": 400})
    call("GET", "/api/keys/{key_id}/usage", 200, "One key", ids={"key_id": free["id"]})
    call("GET", "/api/keys/{key_id}/usage", 403, "Not an admin", key=free["raw_key"], ids={"key_id": free["id"]})
    call("GET", "/api/metrics", 200, "Counters")
    call("GET", "/api/metrics", 401, "No key", key=None)
    for _ in range(12):
        if recorder.client.get("/api/keys/me/usage", headers={"X-API-Key": free["raw_key"]}).status_code == 429:
            break
    call("GET", "/api/keys/me/usage", 429, "Too many requests", key=free["raw_key"])
    call("DELETE", "/api/keys/{key_id}", 200, "Revoked", ids={"key_id": free["id"]})
    call("DELETE", "/api/keys/{key_id}", 404, "Unknown id", ids=missing)
    return verified(receiver.events, hook["secret"])


def verified(events: list[dict[str, Any]], secret: str) -> dict[str, Any]:
    from api.webhooks import signing

    kept = {}
    for event in events:
        headers, body = event["headers"], event["body"]
        if not signing.verify(secret, headers[signing.TIMESTAMP_HEADER], body.encode(), headers[signing.SIGNATURE_HEADER]):
            raise SystemExit("a delivery had a wrong signature")
        kind = f"{headers[signing.EVENT_HEADER]} {json.loads(body)['data'].get('kind', '')}".strip()
        kept.setdefault(kind, {"headers": headers, "body": json.loads(body)})
    print("verified deliveries:", ", ".join(sorted(kept)))
    example_secret = "whsec_" + "0123456789abcdef" * 4
    sample = json.dumps(kept["job.completed video"]["body"], separators=(",", ":"))
    timestamp = str(kept["job.completed video"]["body"]["created"])
    return {"events": kept, "example": {"secret": example_secret, "timestamp": timestamp, "body": sample,
                                        "signature": signing.sign(example_secret, timestamp, sample.encode())}}


def missing_cases(cases: dict[str, list[dict[str, Any]]]) -> list[str]:
    problems = []
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    for path, operations in spec["paths"].items():
        for method in operations:
            if method not in METHODS:
                continue
            name = f"{method.upper()} {path}"
            statuses = [case["status"] for case in cases.get(name, [])]
            if not any(status < 400 for status in statuses) and name not in SUCCESS_NOT_POSSIBLE:
                problems.append(f"{name} has no recorded success")
            if not any(status >= 400 for status in statuses) and name not in ("GET /", "GET /api/config"):
                problems.append(f"{name} has no recorded error")
    return problems


def stack(folder: Path, port: int) -> tuple[list[subprocess.Popen[bytes]], dict[str, str]]:
    from cryptography.fernet import Fernet

    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)]), "PYTHONUNBUFFERED": "1",
                   "DEEPTRACE_DB_PATH": str(folder / "keys.db"), "METRICS_DB_PATH": str(folder / "metrics.db"),
                   "DEEPTRACE_UPLOAD_DIR": str(folder / "jobs"), "DEEPTRACE_WEBHOOK_KEY": Fernet.generate_key().decode(),
                   "DEEPTRACE_WEBHOOK_ALLOW_LOCALHOST": "1"}
    pool = ["--pool=solo"] if os.name == "nt" else ["--concurrency=1"]
    commands = {"api": ["-m", "uvicorn", "api.main:app", "--port", str(port)],
                "worker": ["-m", "celery", "-A", "celery_app", "worker", "--loglevel=info", "--queues=video,default", *pool]}
    running = [subprocess.Popen([sys.executable, *arguments], cwd=ROOT, env=environment,
                                stdout=open(folder / f"{name}.log", "wb"), stderr=subprocess.STDOUT)
               for name, arguments in commands.items()]
    return running, environment


@contextmanager
def server(port: int) -> Iterator[tuple[str, str]]:
    with tempfile.TemporaryDirectory(prefix="deeptrace-record-", ignore_cleanup_errors=True) as name:
        folder = Path(name)
        running, environment = stack(folder, port)
        try:
            url = f"http://127.0.0.1:{port}"
            wait_until(lambda: httpx.get(f"{url}/api/health", timeout=5).json()["redis_connected"], 120, "the API with Redis")
            wait_until(lambda: b"ready." in (folder / "worker.log").read_bytes(), 120, "the worker")
            created = subprocess.run([sys.executable, "scripts/create_admin_key.py", "--name", "recorder"], cwd=ROOT, env=environment,
                                     capture_output=True, text=True, check=True, encoding="utf-8").stdout
            key = re.search(r"dt_[0-9a-f]{32}", created)
            if key is None:
                raise SystemExit("create_admin_key.py printed no key")
            yield url, key.group()
        except BaseException:
            for log in folder.glob("*.log"):
                print(f"--- {log.name}\n" + "\n".join(log.read_text(errors="replace").splitlines()[-25:]), file=sys.stderr)
            raise
        finally:
            for process in running:
                process.terminate()
            for process in running:
                with suppress(subprocess.TimeoutExpired):
                    process.wait(20)


def main() -> None:
    parser = argparse.ArgumentParser(description=(
        "Start the API and a worker, call every endpoint with a good and a bad request, and save the real answers for the website. "
        "Redis must be running. Secrets are replaced before anything is saved."))
    parser.add_argument("--photo", type=Path, default=ROOT / "site" / "public" / "samples" / "stylegan.jpg", help="the photo to send")
    parser.add_argument("--video", type=Path, default=FIXTURES / "two_faces.webm", help="the video to send")
    parser.add_argument("--port", type=int, default=8123, help="a free port for the API")
    parser.add_argument("--check", action="store_true", help="only check that every endpoint has a recorded answer")
    args = parser.parse_args()
    if args.check:
        problems = missing_cases(json.loads(OUT.read_text(encoding="utf-8"))["cases"])
        sys.exit("\n".join(problems) if problems else 0)

    with server(args.port) as (url, key):
        recorder = Recorder(url, key)
        for model in ("efficientnet_b0", "efficientnet_b3", "vit_b16"):
            recorder.client.post("/api/model/load", headers={"X-API-Key": key}, json={"architecture": model}).raise_for_status()
        webhooks = record(recorder, Receiver(), args.photo, args.video)
    problems = missing_cases(recorder.cases)
    if problems:
        raise SystemExit("\n".join(problems))
    OUT.write_text(json.dumps({"cases": dict(sorted(recorder.cases.items())), "webhooks": webhooks}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {sum(len(c) for c in recorder.cases.values())} answers from {len(recorder.cases)} endpoints")


if __name__ == "__main__":
    main()
