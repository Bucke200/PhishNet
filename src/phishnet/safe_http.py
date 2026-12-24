"""Public IPv4-only, DNS-pinned HTTP transport for untrusted URL inspection.

No proxy, cookies, credentials, automatic redirects, or active content.
Each request validates all IPv4 DNS answers, then connects to a numeric
address without another hostname lookup. TLS verifies the original hostname.
Callers must validate each redirect by opening a new connection.
"""

from __future__ import annotations

import http.client
import ipaddress
import queue
import socket
import ssl
import threading
import time
from dataclasses import dataclass
from urllib.parse import quote, urlsplit


class UnsafeTarget(ValueError):
    """The URL is not an allowed public HTTP(S) destination."""


class BodyLimit(ValueError):
    """The response exceeds the inspection limits."""


@dataclass(frozen=True)
class Target:
    scheme: str
    host: str
    port: int
    path: str


def parse_target(url: str) -> Target:
    if len(url) > 8192 or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise UnsafeTarget("invalid URL")
    if "\\" in url:
        raise UnsafeTarget("invalid URL")
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").rstrip(".").encode("idna").decode("ascii").lower()
        port = (
            parts.port
            if parts.port is not None
            else (443 if parts.scheme == "https" else 80)
        )
        if (
            parts.scheme not in ("http", "https")
            or parts.username is not None
            or parts.password is not None
            or not host
            or port != (443 if parts.scheme == "https" else 80)
            or "." not in host
            or host.endswith((".local", ".localhost", ".internal", ".home.arpa"))
        ):
            raise UnsafeTarget("unsupported destination")
    except (ValueError, UnicodeError) as exc:
        raise UnsafeTarget("invalid or unsupported URL") from exc
    path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
    if parts.query:
        path += "?" + quote(parts.query, safe="/%?:@!$&'()*+,;=-._~")
    return Target(parts.scheme, host, port, path)


def resolve_public(target: Target) -> str:
    # AF_INET is intentional: do not permit IPv6 transition/tunnel addresses.
    answers = socket.getaddrinfo(
        target.host, target.port, socket.AF_INET, socket.SOCK_STREAM
    )
    addresses = []
    for answer in answers:
        ip = ipaddress.IPv4Address(str(answer[4][0]))
        if (
            not ip.is_global
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_loopback
            or ip.is_link_local
        ):
            raise UnsafeTarget("non-public DNS answer")
        addresses.append(str(ip))
    if not addresses:
        raise UnsafeTarget("no public IPv4 destination")
    return addresses[0]


# getaddrinfo has no portable timeout. At most four daemon lookups can
# outlive a request; when all are busy, fail fast rather than queue more.
_DNS_SLOTS = threading.BoundedSemaphore(4)


def _resolve_before_deadline(target: Target, deadline: float) -> str:
    if not _DNS_SLOTS.acquire(blocking=False):
        raise TimeoutError("DNS capacity exhausted")
    result: queue.Queue[str | BaseException] = queue.Queue(maxsize=1)

    def worker() -> None:
        try:
            result.put(resolve_public(target))
        except BaseException as exc:
            result.put(exc)
        finally:
            _DNS_SLOTS.release()

    try:
        threading.Thread(target=worker, daemon=True).start()
    except BaseException:
        _DNS_SLOTS.release()
        raise
    try:
        value = result.get(timeout=max(0, deadline - time.monotonic()))
    except queue.Empty as exc:
        raise TimeoutError("DNS deadline exceeded") from exc
    if isinstance(value, BaseException):
        raise value
    return value


def _interrupt(sock: socket.socket) -> None:
    # A wall-clock deadline must also interrupt buffered header/chunk reads,
    # which can otherwise continue indefinitely if each read gets one byte.
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class PinnedResponse:
    def __init__(
        self,
        response: http.client.HTTPResponse,
        connection: http.client.HTTPConnection,
        sock: socket.socket | None = None,
        timer: threading.Timer | None = None,
    ) -> None:
        self._response = response
        self._connection = connection
        self._sock = sock
        self._timer = timer
        self.status_code = response.status
        self.headers = {key.lower(): value for key, value in response.getheaders()}

    def read_limited(self, limit: int, deadline: float) -> bytes:
        if self.headers.get("content-encoding", "identity").lower() != "identity":
            raise BodyLimit("compressed response not supported")
        length = self.headers.get("content-length")
        if length is not None:
            try:
                if int(length) < 0 or int(length) > limit:
                    raise BodyLimit("response too large")
            except ValueError as exc:
                raise BodyLimit("invalid or excessive content length") from exc
        data = bytearray()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("fetch deadline exceeded")
            if self._sock is not None:
                self._sock.settimeout(remaining)
            # read1 returns after a single underlying read, so slow responses
            # cannot bypass the total body deadline through repeated chunks.
            chunk = self._response.read1(min(16384, limit + 1 - len(data)))
            if time.monotonic() >= deadline:
                raise TimeoutError("fetch deadline exceeded")
            if not chunk:
                return bytes(data)
            data.extend(chunk)
            if len(data) > limit:
                raise BodyLimit("response too large")

    def close(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._response.close()
        self._connection.close()
        if self._sock is not None:
            self._sock.close()


def get(
    url: str, timeout: float, *, user_agent: str = "PhishNet/2.0"
) -> PinnedResponse:
    """One vetted GET; no redirect, body read, or trust in ambient proxy settings."""
    deadline = time.monotonic() + timeout
    target = parse_target(url)
    address = _resolve_before_deadline(target, deadline)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("DNS deadline exceeded")
    conn = http.client.HTTPConnection(target.host, target.port, timeout=remaining)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    timer: threading.Timer | None = None
    try:
        sock.settimeout(remaining)
        sock.connect((address, target.port))
        if target.scheme == "https":
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("connection deadline exceeded")
            sock.settimeout(remaining)
            sock = ssl.create_default_context().wrap_socket(
                sock, server_hostname=target.host
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("connection deadline exceeded")
        sock.settimeout(remaining)
        conn.sock = sock
        timer = threading.Timer(remaining, _interrupt, args=(sock,))
        timer.daemon = True
        timer.start()
        # Never let HTTPConnection reconnect to the original hostname.
        conn.auto_open = 0
        conn.request(
            "GET",
            target.path,
            headers={
                "Host": target.host,
                "User-Agent": user_agent,
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Encoding": "identity",
                "Connection": "close",
            },
        )
        response = conn.getresponse()
        if time.monotonic() >= deadline:
            response.close()
            raise TimeoutError("header deadline exceeded")
        return PinnedResponse(response, conn, sock, timer)
    except BaseException as exc:
        if timer is not None:
            timer.cancel()
        sock.close()
        conn.close()
        if isinstance(exc, Exception) and time.monotonic() >= deadline:
            raise TimeoutError("fetch deadline exceeded") from exc
        raise
