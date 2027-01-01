from __future__ import annotations

import http.client
import os
import socket
import ssl
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from ipaddress import IPv6Address, ip_address, ip_network
from urllib.parse import SplitResult, urlsplit

ALLOW_LOCALHOST_SETTING = "DEEPTRACE_WEBHOOK_ALLOW_LOCALHOST"
CONNECT_SECONDS = 5.0
TOTAL_SECONDS = 10.0
MAX_URL_LENGTH = 2048

NEVER = [ip_network(block) for block in (
    "168.63.129.16/32", "192.88.99.0/24", "64:ff9b::/96", "64:ff9b:1::/48", "2001::/32", "2002::/16", "fec0::/10")]


class NotAllowed(ValueError):
    pass


class NotFound(ValueError):
    pass


@dataclass(frozen=True)
class Attempt:
    status_code: int | None
    error: str | None
    duration_ms: int
    final: bool = False

    @property
    def delivered(self) -> bool:
        return self.status_code is not None and 200 <= self.status_code < 300


def localhost_allowed() -> bool:
    return os.environ.get(ALLOW_LOCALHOST_SETTING, "").strip().lower() in {"1", "true", "yes"}


def address_allowed(text: str, allow_localhost: bool) -> bool:
    address = ip_address(text.split("%", 1)[0])
    if isinstance(address, IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    if address.is_loopback:
        return allow_localhost
    blocked = any(address.version == block.version and address in block for block in NEVER)
    return address.is_global and not address.is_multicast and not address.is_reserved and not blocked


def parse(url: str) -> tuple[SplitResult, str, int]:
    if len(url) > MAX_URL_LENGTH or any(c.isspace() or ord(c) < 32 for c in url):
        raise NotAllowed("The address is too long or contains spaces.")
    try:
        parts = urlsplit(url)
        port = parts.port
        host = (parts.hostname or "").encode("idna").decode() if ":" not in (parts.hostname or "") else parts.hostname
    except (ValueError, UnicodeError):
        raise NotAllowed("This is not a valid web address.") from None
    if parts.scheme not in {"https", "http"} or not host:
        raise NotAllowed("The address must start with https://.")
    if parts.username is not None or parts.password is not None:
        raise NotAllowed("The address must not contain a user name or password.")
    return parts, host, port or (443 if parts.scheme == "https" else 80)


def resolve(host: str, port: int) -> list[str]:
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        raise NotFound("The host name could not be found.") from None
    return list(dict.fromkeys(str(entry[4][0]) for entry in found))


def check(url: str, allow_localhost: bool) -> tuple[SplitResult, str, int, list[str]]:
    parts, host, port = parse(url)
    if parts.scheme == "http" and not allow_localhost:
        raise NotAllowed("The address must start with https://.")
    addresses = resolve(host, port)
    if not addresses or not all(address_allowed(address, allow_localhost) for address in addresses):
        raise NotAllowed("The address points to a private or reserved network.")
    if parts.scheme == "http" and not all(ip_address(address.split("%", 1)[0]).is_loopback for address in addresses):
        raise NotAllowed("Only localhost may be used without https.")
    return parts, host, port, addresses


class PinnedConnection(http.client.HTTPConnection):
    def __init__(self, host: str, port: int, address: str, tls: bool, allow_localhost: bool):
        super().__init__(host, port, timeout=CONNECT_SECONDS)
        self.address = address
        self.tls = tls
        self.allow_localhost = allow_localhost

    def connect(self) -> None:
        self.sock = socket.create_connection((self.address, self.port), self.timeout)
        if not address_allowed(self.sock.getpeername()[0], self.allow_localhost):
            self.sock.close()
            raise NotAllowed("The address points to a private or reserved network.")
        if self.tls:
            self.sock = ssl.create_default_context().wrap_socket(self.sock, server_hostname=self.host)

    def abort(self) -> None:
        if self.sock:
            with suppress(OSError):
                self.sock.shutdown(socket.SHUT_RDWR)


def reason(error: Exception) -> str:
    if isinstance(error, NotAllowed | NotFound):
        return str(error)
    if isinstance(error, ssl.SSLError):
        return "The secure connection failed. Check the certificate."
    if isinstance(error, TimeoutError):
        return "The receiver did not answer in time."
    if isinstance(error, ConnectionRefusedError):
        return "The receiver refused the connection."
    return "The connection failed or was closed early."


def post(url: str, body: bytes, headers: dict[str, str], allow_localhost: bool) -> Attempt:
    started = time.monotonic()
    connection: PinnedConnection | None = None
    expired = threading.Event()

    def stop() -> None:
        expired.set()
        if connection:
            connection.abort()

    timer = threading.Timer(TOTAL_SECONDS, stop)
    timer.daemon = True
    timer.start()

    def elapsed() -> int:
        return round((time.monotonic() - started) * 1000)

    try:
        parts, host, port, addresses = check(url, allow_localhost)
        connection = PinnedConnection(host, port, addresses[0], parts.scheme == "https", allow_localhost)
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        connection.request("POST", path, body, headers)
        status = connection.getresponse().status
        if expired.is_set():
            raise TimeoutError
        redirected = 300 <= status < 400
        return Attempt(status, "Redirects are not followed." if redirected else None, elapsed())
    except (OSError, ValueError, http.client.HTTPException) as error:
        late = TimeoutError() if expired.is_set() else error
        return Attempt(None, reason(late), elapsed(), final=isinstance(error, NotAllowed))
    finally:
        timer.cancel()
        if connection:
            connection.close()
