from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import redis
from worker import events

from api.webhooks import sending, signing, store

log = logging.getLogger("deeptrace.webhooks")

SENDERS = 4
IDLE_SECONDS = 1.0
REDIS_WAIT_SECONDS = 2
REDIS_RETRY_SECONDS = 5.0
PRUNE_SECONDS = 3600.0

due = threading.Event()


def emit(event: dict[str, Any], only: str | None = None) -> list[str]:
    queued = store.queue(event, only)
    due.set()
    return queued


def attempt(delivery: dict[str, Any]) -> sending.Attempt:
    try:
        secret = store.open_secret(delivery["sealed_secret"])
    except store.NotConfigured as error:
        return sending.Attempt(None, str(error), 0)
    body = delivery["body"].encode()
    headers = signing.headers(secret, delivery["event"], delivery["id"], body, int(time.time()))
    return sending.post(delivery["url"], body, headers, sending.localhost_allowed())


def deliver(delivery: dict[str, Any]) -> str:
    outcome = attempt(delivery)
    status = store.record(delivery, outcome, time.time())
    log.info("delivery %s: %s, answer %s, %d ms", delivery["id"], status, outcome.status_code, outcome.duration_ms)
    return status


class Dispatcher:
    def __init__(self, connect: Callable[[], redis.Redis]):
        self.connect = connect
        self.stopping = threading.Event()
        self.slots = threading.Semaphore(SENDERS)
        self.pool = ThreadPoolExecutor(SENDERS, thread_name_prefix="webhook-send")
        self.threads = [threading.Thread(target=self.guard, args=(work,), daemon=True, name=f"webhook-{work.__name__}")
                        for work in (self.listen, self.schedule)]

    def start(self) -> None:
        for thread in self.threads:
            thread.start()

    def stop(self) -> None:
        self.stopping.set()
        due.set()
        for thread in self.threads:
            thread.join(REDIS_WAIT_SECONDS + 1)
        self.pool.shutdown(wait=False, cancel_futures=True)

    def guard(self, work: Callable[[], None]) -> None:
        while not self.stopping.is_set():
            try:
                work()
            except redis.RedisError:
                self.stopping.wait(REDIS_RETRY_SECONDS)
            except Exception:
                log.exception("the webhook %s loop failed and starts again", work.__name__)
                self.stopping.wait(REDIS_RETRY_SECONDS)

    def listen(self) -> None:
        client = self.connect()
        events.recover(client)
        while not self.stopping.is_set():
            raw = events.take(client, REDIS_WAIT_SECONDS)
            if raw:
                emit(json.loads(raw))
                events.acknowledge(client, raw)

    def schedule(self) -> None:
        pruned = 0.0
        while not self.stopping.is_set():
            due.clear()
            if time.monotonic() - pruned > PRUNE_SECONDS or not pruned:
                store.prune(time.time())
                pruned = time.monotonic()
            if not self.start_next():
                due.wait(IDLE_SECONDS)

    def start_next(self) -> bool:
        self.slots.acquire()
        started = False
        try:
            delivery = None if self.stopping.is_set() else store.claim(time.time())
            if delivery:
                self.pool.submit(self.send, delivery)
                started = True
        finally:
            if not started:
                self.slots.release()
        return started

    def send(self, delivery: dict[str, Any]) -> None:
        try:
            deliver(delivery)
        except Exception:
            log.exception("delivery %s could not be recorded", delivery["id"])
        finally:
            self.slots.release()
