from __future__ import annotations

import io
import json
import socket
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import api.auth.keys as keys
import api.auth.ratelimit as ratelimit
import api.main as main
import fakeredis
import pytest
import worker.storage as storage
import worker.tasks as tasks
from api.webhooks import dispatcher, sending, signing, store
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from worker import events

from deepfake_recognition.checkpoint import save_checkpoint
from tests.conftest import ARCH, TinyNet, drawn_photo

PUBLIC = "93.184.215.14"


class Receiver:
    def __init__(self):
        self.answers: list[int] = []
        self.received: list[tuple[dict[str, str], bytes]] = []
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                receiver.received.append((dict(self.headers), body))
                status = receiver.answers.pop(0) if receiver.answers else 200
                self.send_response(status)
                if 300 <= status < 400:
                    self.send_header("Location", "http://127.0.0.1:1/")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/hook"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def receiver():
    found = Receiver()
    yield found
    found.server.shutdown()
    found.server.server_close()


@pytest.fixture
def broker(monkeypatch):
    client = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(storage, "_r", lambda: client)
    monkeypatch.setattr(ratelimit, "_r", lambda: client)
    monkeypatch.setattr(ratelimit, "_silent_until", 0.0)
    monkeypatch.setattr(events, "take", lambda found, wait: found.lmove(events.QUEUE, events.IN_PROGRESS, "RIGHT", "LEFT") or time.sleep(0.05))
    return client


@pytest.fixture
def api(tmp_path, monkeypatch, broker):
    monkeypatch.setattr(keys, "DB_PATH", str(tmp_path / "keys.db"))
    monkeypatch.setenv(store.KEY_SETTING, Fernet.generate_key().decode())
    monkeypatch.setenv(sending.ALLOW_LOCALHOST_SETTING, "1")
    monkeypatch.setattr(main.limiter, "enabled", False)
    monkeypatch.setattr(main.redis.Redis, "from_url", lambda *args, **kwargs: broker)
    with TestClient(main.app) as client:
        yield client


@pytest.fixture
def paused(monkeypatch):
    monkeypatch.setattr(dispatcher.Dispatcher, "start", lambda self: None)
    monkeypatch.setattr(dispatcher.Dispatcher, "stop", lambda self: None)


async def new_key(name: str, tier: str = "pro") -> dict[str, str]:
    record = await keys.create_key(name, tier)
    return {"X-API-Key": record["raw_key"], "id": record["id"]}


def auth(key: dict[str, str]) -> dict[str, str]:
    return {"X-API-Key": key["X-API-Key"]}


def deliver_due(now: float) -> str | None:
    delivery = store.claim(now)
    return store.record(delivery, dispatcher.attempt(delivery), now) if delivery else None


def wait_for(check, seconds: float = 10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("nothing happened in time")


def test_signature_covers_the_time_and_the_exact_body():
    body = b'{"id":"evt_1"}'
    signature = signing.sign("whsec_test", 1_800_000_000, body)
    assert signature == "sha256=45705be2a45ab5acdd1395cc695e9e7073125385ec24194921c401dff44176f8"
    good = {"secret": "whsec_test", "timestamp": "1800000000", "body": body, "signature": signature, "now": 1_800_000_010}
    assert signing.verify(**good)
    for change in ({"secret": "whsec_other"}, {"timestamp": "1800000001"}, {"body": body + b" "},
                   {"signature": "sha256=" + "0" * 64}, {"signature": "ä"}, {"timestamp": "now"}, {"now": 1_800_000_400}):
        assert not signing.verify(**{**good, **change}), change


@pytest.mark.parametrize("address", [
    "10.0.0.1", "172.16.0.1", "192.168.1.1", "169.254.169.254", "100.100.100.200", "168.63.129.16", "0.0.0.0", "224.0.0.1",
    "255.255.255.255", "::", "fe80::1", "fc00::1", "fd00:ec2::254", "ff02::1", "::ffff:10.0.0.1", "64:ff9b::a00:1", "2002:a00:1::"])
def test_private_addresses_are_never_allowed(address):
    assert not sending.address_allowed(address, allow_localhost=False)
    assert not sending.address_allowed(address, allow_localhost=True)


def test_localhost_needs_the_setting_and_public_addresses_do_not():
    for address in ("127.0.0.1", "127.8.8.8", "::1", "::ffff:127.0.0.1"):
        assert not sending.address_allowed(address, False) and sending.address_allowed(address, True)
    for address in (PUBLIC, "2606:4700:4700::1111"):
        assert sending.address_allowed(address, False)


@pytest.mark.parametrize("url", [
    "http://example.com/", "ftp://example.com/", "https://user:pass@example.com/", "https://", "https://example.com:99999/",
    "https://exa mple.com/", "https://10.0.0.1/", "https://[::1]/", "https://2130706433/", "https://127.1/", "file:///etc/passwd"])
def test_bad_addresses_are_refused(url, monkeypatch):
    real = socket.getaddrinfo

    def lookup(host, port, *args, **kwargs):
        if host == "example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (PUBLIC, port))]
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    with pytest.raises((sending.NotAllowed, sending.NotFound)):
        sending.check(url, allow_localhost=False)


def answers(monkeypatch, *lists):
    remaining = list(lists)

    def lookup(host, port, *args, **kwargs):
        found = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port)) for address in found]

    monkeypatch.setattr(socket, "getaddrinfo", lookup)


def test_one_private_address_among_public_ones_is_enough_to_refuse(monkeypatch):
    answers(monkeypatch, [PUBLIC, "10.0.0.1"])
    with pytest.raises(sending.NotAllowed):
        sending.check("https://example.com/", allow_localhost=False)


def test_changed_dns_cannot_reach_a_private_address(monkeypatch):
    answers(monkeypatch, [PUBLIC], ["169.254.169.254"])
    sending.check("https://example.com/", allow_localhost=False)
    attempt = sending.post("https://example.com/", b"{}", {}, allow_localhost=False)
    assert attempt.final and attempt.status_code is None and "private" in attempt.error


def test_the_checked_address_is_the_one_connected_to(monkeypatch):
    answers(monkeypatch, [PUBLIC])
    connected = []

    def connect(address, timeout):
        connected.append(address)
        raise ConnectionRefusedError

    monkeypatch.setattr(socket, "create_connection", connect)
    attempt = sending.post("https://example.com/", b"{}", {}, allow_localhost=False)
    assert connected == [(PUBLIC, 443)] and not attempt.final and "refused" in attempt.error


def test_the_connected_address_is_checked_again(receiver):
    connection = sending.PinnedConnection("example.com", receiver.server.server_port, "127.0.0.1", tls=False, allow_localhost=False)
    with pytest.raises(sending.NotAllowed):
        connection.connect()


def test_a_silent_receiver_is_cut_off(monkeypatch):
    monkeypatch.setattr(sending, "CONNECT_SECONDS", 0.3)
    with socket.create_server(("127.0.0.1", 0)) as silent:
        attempt = sending.post(f"http://127.0.0.1:{silent.getsockname()[1]}/", b"{}", {}, allow_localhost=True)
    assert attempt.status_code is None and "in time" in attempt.error and attempt.duration_ms < 3000


def test_a_receiver_that_drips_bytes_is_cut_off(monkeypatch):
    monkeypatch.setattr(sending, "TOTAL_SECONDS", 0.5)
    with socket.create_server(("127.0.0.1", 0)) as server:
        def drip():
            client = server.accept()[0]
            with client, suppress(OSError):
                client.sendall(b"HTTP/1.1 200 OK\r\nX-Slow: ")
                for _ in range(200):
                    client.sendall(b"a")
                    time.sleep(0.05)

        threading.Thread(target=drip, daemon=True).start()
        attempt = sending.post(f"http://127.0.0.1:{server.getsockname()[1]}/", b"{}", {}, allow_localhost=True)
    assert attempt.status_code is None and "in time" in attempt.error and attempt.duration_ms < 3000


@pytest.mark.anyio
async def test_create_list_and_delete(paused, api):
    alice, bob = await new_key("alice"), await new_key("bob")
    created = api.post("/api/webhooks", headers=auth(alice), json={"url": "http://127.0.0.1:9/hook", "events": ["job.failed", "job.failed"]})
    assert created.status_code == 201
    webhook = created.json()
    assert webhook["secret"].startswith("whsec_") and webhook["events"] == ["job.failed"]
    listed = api.get("/api/webhooks", headers=auth(alice))
    assert [w["id"] for w in listed.json()["webhooks"]] == [webhook["id"]] and webhook["secret"] not in listed.text
    with store.database() as database:
        database.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert webhook["secret"].encode() not in main.Path(keys.DB_PATH).read_bytes()

    path = f"/api/webhooks/{webhook['id']}"
    assert api.get("/api/webhooks", headers=auth(bob)).json() == {"webhooks": []}
    for method, address in (("DELETE", path), ("POST", f"{path}/test"), ("GET", f"{path}/deliveries")):
        refused = api.request(method, address, headers=auth(bob))
        assert refused.status_code == 404 and refused.json()["error"]["code"] == "webhook_not_found"
    assert api.delete(path, headers=auth(alice)).json() == {"id": webhook["id"], "status": "deleted"}
    assert api.get("/api/webhooks", headers=auth(alice)).json() == {"webhooks": []}


@pytest.mark.anyio
async def test_refusals(paused, api, monkeypatch):
    key = await new_key("alice")

    def create(**body):
        return api.post("/api/webhooks", headers=auth(key), json=body)

    assert create(url="https://192.168.0.1/").json()["error"]["code"] == "webhook_address_refused"
    assert create(url="http://127.0.0.1:9/", events=[]).status_code == 422
    assert create(url="http://127.0.0.1:9/", events=["job.exploded"]).status_code == 422
    for _ in range(store.MAX_PER_KEY):
        assert create(url="http://127.0.0.1:9/").status_code == 201
    assert create(url="http://127.0.0.1:9/").json()["error"]["code"] == "too_many_webhooks"
    monkeypatch.delenv(sending.ALLOW_LOCALHOST_SETTING)
    assert create(url="http://127.0.0.1:9/").json()["error"]["code"] == "webhook_address_refused"
    monkeypatch.delenv(store.KEY_SETTING)
    assert create(url="https://example.com/").json()["error"]["code"] == "webhooks_not_configured"


@pytest.mark.anyio
async def test_retry_then_success_keeps_the_delivery_id(paused, api, receiver):
    key = await new_key("alice")
    webhook = api.post("/api/webhooks", headers=auth(key), json={"url": receiver.url}).json()
    receiver.answers = [500, 302, 200]
    delivery_id = api.post(f"/api/webhooks/{webhook['id']}/test", headers=auth(key)).json()["delivery_id"]
    now = time.time()
    assert deliver_due(now) == "pending"
    assert deliver_due(now + store.RETRY_DELAYS[0] - 1) is None
    assert deliver_due(now + store.RETRY_DELAYS[0]) == "pending"
    assert deliver_due(now + sum(store.RETRY_DELAYS[:2])) == "delivered"
    assert deliver_due(now + 10 ** 6) is None
    assert {headers[signing.DELIVERY_HEADER] for headers, _ in receiver.received} == {delivery_id}
    for headers, body in receiver.received:
        assert signing.verify(webhook["secret"], headers[signing.TIMESTAMP_HEADER], body, headers[signing.SIGNATURE_HEADER])
        assert headers[signing.EVENT_HEADER] == json.loads(body)["type"] == "webhook.test"
    log = api.get(f"/api/webhooks/{webhook['id']}/deliveries", headers=auth(key)).json()["deliveries"][0]
    assert log["id"] == delivery_id and log["status"] == "delivered" and log["next_attempt_at"] is None
    assert [(a["number"], a["status_code"]) for a in log["attempts"]] == [(1, 500), (2, 302), (3, 200)]
    assert log["attempts"][1]["error"] == "Redirects are not followed."


@pytest.mark.anyio
async def test_gives_up_after_the_last_attempt(paused, api, receiver):
    key = await new_key("alice")
    webhook = api.post("/api/webhooks", headers=auth(key), json={"url": receiver.url}).json()
    receiver.answers = [503] * 20
    api.post(f"/api/webhooks/{webhook['id']}/test", headers=auth(key))
    now, results = time.time(), []
    for wait in (0, *store.RETRY_DELAYS):
        now += wait
        results.append(deliver_due(now))
    assert results == ["pending"] * len(store.RETRY_DELAYS) + ["failed"]
    assert deliver_due(now + 10 ** 6) is None and len(receiver.received) == len(store.RETRY_DELAYS) + 1


@pytest.mark.anyio
async def test_events_reach_only_subscribed_webhooks_of_the_owner_once(paused, api):
    alice, bob = await new_key("alice"), await new_key("bob")
    address = {"url": "http://127.0.0.1:9/"}
    wanted = api.post("/api/webhooks", headers=auth(alice), json={**address, "events": ["job.completed"]}).json()
    api.post("/api/webhooks", headers=auth(alice), json={**address, "events": ["job.failed"]})
    api.post("/api/webhooks", headers=auth(bob), json=address)
    event = events.job_event("job-1", "video", "done", alice["id"], {"p_fake": 0.9, "visual_result": {}})
    assert len(store.queue(event)) == 1 and store.queue(event) == []
    delivery = store.claim(time.time())
    assert delivery["webhook_id"] == wanted["id"] and json.loads(delivery["body"])["data"]["result"] == {"p_fake": 0.9}
    assert store.claim(time.time()) is None
    await keys.revoke_key(alice["id"])
    assert store.queue(events.job_event("job-2", "video", "done", alice["id"])) == []


def test_a_job_ends_only_once(broker):
    job_id = storage.create_job("clip.mp4", ARCH, 1, {"submitted_by": "alice"})
    assert storage.set_cancelled(job_id) and not storage.set_result(job_id, {"p_fake": 1}) and not storage.set_error(job_id, "late")
    assert storage.get_job(job_id)["status"] == "cancelled" and broker.llen(events.QUEUE) == 1


@pytest.mark.anyio
async def test_a_video_job_is_delivered_from_upload_to_receiver(api, broker, receiver, monkeypatch, tmp_path, tiny_factory, toy_video):
    checkpoint = tmp_path / "best.pth"
    save_checkpoint(checkpoint, TinyNet(), ARCH)
    monkeypatch.setitem(main.SUPPORTED_ARCHITECTURES, ARCH, str(checkpoint))
    monkeypatch.setattr(tasks, "_worker_models", {})
    monkeypatch.setattr(main, "VIDEO_UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(main._celery_app, "send_task", lambda name, kwargs, **_: tasks.analyse_video.apply(kwargs=kwargs))
    alice = await new_key("alice")
    webhook = api.post("/api/webhooks", headers=auth(alice), json={"url": receiver.url}).json()

    def send(contents):
        answer = api.post("/api/predict/video", headers=auth(alice), params={"model": ARCH, "sample_every_n_sec": 0.2},
                          files={"file": ("clip.mp4", io.BytesIO(contents), "video/mp4")})
        assert answer.status_code == 200, answer.text
        return answer.json()["job_id"]

    job_id = send(toy_video(drawn_photo(0, fake=False)))
    headers, body = wait_for(lambda: receiver.received and receiver.received[0])
    event = json.loads(body)
    assert signing.verify(webhook["secret"], headers[signing.TIMESTAMP_HEADER], body, headers[signing.SIGNATURE_HEADER])
    assert event["type"] == headers[signing.EVENT_HEADER] == "job.completed" and event["data"]["job_id"] == job_id
    job = api.get(event["data"]["poll_url"], headers=auth(alice)).json()
    assert job["status"] == "done" and job["result"]["p_fake"] == event["data"]["result"]["p_fake"]

    failed = send(b"this is not a video")
    _, body = wait_for(lambda: len(receiver.received) > 1 and receiver.received[1])
    assert json.loads(body)["type"] == "job.failed" and json.loads(body)["data"]["job_id"] == failed
    assert "could not be read as a video" in json.loads(body)["data"]["error"]
    assert not list(tmp_path.glob("*.mp4.*")) and [p.name for p in tmp_path.glob("*.mp4")] == ["clip.mp4"]


@pytest.mark.anyio
async def test_explanations_can_be_cancelled_and_belong_to_one_key(api, receiver):
    alice, bob = await new_key("alice"), await new_key("bob")
    api.post("/api/webhooks", headers=auth(alice), json={"url": receiver.url})
    started, release = threading.Event(), threading.Event()

    def work():
        started.set()
        release.wait(10)
        return {"explainability": None, "explainability_meta": {}}

    def notify(job_id, job):
        dispatcher.emit(events.job_event(job_id, "explanation", job["status"], alice["id"], error=job["error"]))

    job_id = main.EXPLAIN_CACHE.submit(work, owner=alice["id"], on_finish=notify)
    assert started.wait(5)
    assert api.get(f"/api/explain/{job_id}", headers=auth(bob)).status_code == 404
    assert api.get(f"/api/explain/{job_id}", headers=auth(alice)).json()["status"] == "running"
    assert api.post(f"/api/explain/{job_id}/cancel", headers=auth(alice)).json()["status"] == "cancelled"
    release.set()
    _, body = wait_for(lambda: receiver.received and receiver.received[0])
    assert json.loads(body)["type"] == "job.cancelled" and json.loads(body)["data"]["kind"] == "explanation"
    assert api.get(f"/api/explain/{job_id}", headers=auth(alice)).json()["status"] == "cancelled"


@pytest.mark.anyio
async def test_a_key_cannot_start_more_jobs_than_its_tier_allows(paused, api, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "VIDEO_UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(main._celery_app, "send_task", lambda *args, **kwargs: main.AsyncResult("waiting"))
    key = await new_key("alice", "free")

    def send():
        return api.post("/api/predict/video", headers=auth(key), files={"file": ("a.mp4", b"x", "video/mp4")})

    first = send()
    assert first.status_code == 200 and len(list(tmp_path.glob("*.mp4"))) == 1
    assert send().json()["error"]["code"] == "too_many_jobs"
    assert api.post(first.json()["cancel_url"], headers=auth(key)).json()["status"] == "cancelled"
    assert not list(tmp_path.glob("*.mp4")) and send().status_code == 200
