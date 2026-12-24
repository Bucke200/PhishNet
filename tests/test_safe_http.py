"""Security regression tests: no real network or cloud credentials."""

from __future__ import annotations

import http.client
import io
import socket
import ssl
import threading
import time
from unittest.mock import MagicMock

import pytest

from phishnet import safe_http
from phishnet.fetcher import app as fetcher
from phishnet.serving import shortener


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/x",
        "https://host.example:8443/",
        "https://user:pass@host.example/",
        "http://localhost/",
        "http://metadata.google.internal/",
        "https://[::1]/",
    ],
)
def test_reject_unsupported_targets(url: str) -> None:
    with pytest.raises(safe_http.UnsafeTarget):
        safe_http.parse_target(url)


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.20.30.40",
        "169.254.1.2",
        "100.64.0.1",
        "192.168.0.1",
        "224.0.0.1",
    ],
)
def test_reject_non_public_dns_answers(
    monkeypatch: pytest.MonkeyPatch, address: str
) -> None:
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 80)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 80)),
        ],
    )
    with pytest.raises(safe_http.UnsafeTarget):
        safe_http.resolve_public(safe_http.parse_target("http://site.example/"))


def test_tls_pins_connection_and_preserves_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dns = MagicMock(
        return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443))]
    )
    raw = MagicMock()
    tls = MagicMock()
    context = MagicMock()
    context.wrap_socket.return_value = tls
    conn = MagicMock()
    conn.getresponse.return_value.status = 200
    conn.getresponse.return_value.getheaders.return_value = []
    monkeypatch.setattr(socket, "getaddrinfo", dns)
    monkeypatch.setattr(socket, "socket", MagicMock(return_value=raw))
    monkeypatch.setattr(ssl, "create_default_context", MagicMock(return_value=context))
    monkeypatch.setattr(http.client, "HTTPConnection", MagicMock(return_value=conn))
    response = safe_http.get("https://site.example/path?x=1#fragment", 5)
    dns.assert_called_once()
    raw.connect.assert_called_once_with(("8.8.8.8", 443))
    context.wrap_socket.assert_called_once_with(raw, server_hostname="site.example")
    assert conn.sock is tls and conn.auto_open == 0
    assert conn.request.call_args.args == ("GET", "/path?x=1")
    headers = conn.request.call_args.kwargs["headers"]
    assert headers["Host"] == "site.example" and "Authorization" not in headers
    response.close()


def test_redirect_revalidates_and_never_reads_denied_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = MagicMock(
        status_code=302, headers={"location": "http://private.example/"}
    )
    get = MagicMock(side_effect=[response, safe_http.UnsafeTarget("denied")])
    monkeypatch.setattr(safe_http, "get", get)
    result = fetcher.fetch_page("https://public.example/")
    assert result.error == "unsafe_target" and not result.ok
    response.close.assert_called_once()
    response.read_limited.assert_not_called()
    assert get.call_count == 2


def test_shortener_uses_safe_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    get = MagicMock(side_effect=safe_http.UnsafeTarget("denied"))
    monkeypatch.setattr(safe_http, "get", get)
    result = shortener.resolve("https://bit.ly/x")
    assert not result.resolved
    get.assert_called_once()


def test_body_limit() -> None:
    raw = MagicMock()
    raw.status = 200
    raw.getheaders.return_value = []
    raw.read1.side_effect = io.BytesIO(b"a" * 10).read1
    conn = MagicMock()
    conn.sock = None
    response = safe_http.PinnedResponse(raw, conn)
    with pytest.raises(safe_http.BodyLimit):
        response.read_limited(5, time.monotonic() + 1)


def test_dns_deadline_does_not_wait_for_stuck_resolver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    finished = threading.Event()

    def slow(target: safe_http.Target) -> str:
        try:
            release.wait(3)
            return "8.8.8.8"
        finally:
            finished.set()

    monkeypatch.setattr(safe_http, "resolve_public", slow)
    start = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            safe_http._resolve_before_deadline(
                safe_http.parse_target("https://site.example/"), start + 0.05
            )
        assert time.monotonic() - start < 1
    finally:
        release.set()
        assert finished.wait(1)


def test_header_deadline_interrupts_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(safe_http, "resolve_public", lambda target: "8.8.8.8")
    interrupted = threading.Event()
    raw = MagicMock()
    raw.shutdown.side_effect = lambda how: interrupted.set()
    conn = MagicMock()

    def slow_headers() -> None:
        assert interrupted.wait(2)
        raise http.client.RemoteDisconnected("interrupted")

    conn.getresponse.side_effect = slow_headers
    monkeypatch.setattr(socket, "socket", MagicMock(return_value=raw))
    monkeypatch.setattr(http.client, "HTTPConnection", MagicMock(return_value=conn))
    with pytest.raises(TimeoutError):
        safe_http.get("http://site.example/", 0.1)
    raw.shutdown.assert_called_once_with(socket.SHUT_RDWR)
    raw.close.assert_called_once()
