"""Bound public API work before JSON parsing or model inference."""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Callable

import anyio
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_BODY_BYTES = 16 * 1024
MAX_IN_FLIGHT = 16
BODY_TIMEOUT_SECONDS = 5
REQUESTS_PER_MINUTE = 60
REQUEST_BURST = 20


class RateBudget:
    """Per-process token bucket shared by prediction and explanation.

    No client identifiers, forwarded IP headers or unbounded key table.
    This bounds sustained work, not Cloud Run billing or the shared Tier-2
    daily quota. Cold starts and additional instances have independent buckets.
    """

    def __init__(
        self,
        per_minute: int,
        burst: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if per_minute <= 0 or burst <= 0:
            raise ValueError("Rate and burst must be positive")
        self.rate = per_minute / 60
        self.burst = burst
        self.tokens = float(burst)
        self.clock = clock
        self.updated = clock()
        self.lock = threading.Lock()

    def admit(self) -> int:
        """Return zero if admitted, otherwise the Retry-After seconds."""
        with self.lock:
            now = self.clock()
            self.tokens = min(
                self.burst, self.tokens + max(0, now - self.updated) * self.rate
            )
            self.updated = now
            if self.tokens < 1:
                return max(1, math.ceil((1 - self.tokens) / self.rate))
            self.tokens -= 1
            return 0


class RequestGuard:
    """Bound per-process concurrency and input size without changing clients.

    Origin checks protect against browser-origin abuse, not direct API callers.
    No Origin is required for existing extension and CLI clients.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        origins: list[str],
        origin_regex: str | None,
        max_in_flight: int = MAX_IN_FLIGHT,
        per_minute: int = REQUESTS_PER_MINUTE,
        burst: int = REQUEST_BURST,
        paths: tuple[str, ...] = ("/predict", "/explain"),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.app = app
        self.origins = frozenset(origins)
        self.regex = re.compile(origin_regex) if origin_regex else None
        self.slots = threading.BoundedSemaphore(max_in_flight)
        self.rate_budget = RateBudget(per_minute, burst, clock)
        self.paths = paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].rstrip("/") not in self.paths
        ):
            await self.app(scope, receive, send)
            return

        async def reject(status: int, detail: str, retry_after: int = 1) -> None:
            headers = {"Cache-Control": "no-store"}
            if status == 429:
                headers["Retry-After"] = str(retry_after)
            await JSONResponse({"detail": detail}, status_code=status, headers=headers)(
                scope, receive, send
            )

        origins = [v.decode("latin-1") for k, v in scope["headers"] if k == b"origin"]
        if origins and (
            len(origins) != 1
            or (
                origins[0] not in self.origins
                and (self.regex is None or self.regex.fullmatch(origins[0]) is None)
            )
        ):
            await reject(403, "Origin not allowed")
            return
        lengths = [v for k, v in scope["headers"] if k == b"content-length"]
        if lengths:
            if len(lengths) != 1 or not lengths[0].isdigit() or len(lengths[0]) > 10:
                await reject(400, "Invalid Content-Length")
                return
            if int(lengths[0]) > MAX_BODY_BYTES:
                await reject(413, "Request body too large")
                return
        if not self.slots.acquire(blocking=False):
            await reject(429, "Server busy; retry shortly")
            return
        try:
            retry_after = self.rate_budget.admit()
            if retry_after:
                await reject(429, "Request rate exceeded", retry_after)
                return
            buffer = bytearray()
            try:
                with anyio.fail_after(BODY_TIMEOUT_SECONDS):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        chunk = message.get("body", b"")
                        if len(buffer) + len(chunk) > MAX_BODY_BYTES:
                            await reject(413, "Request body too large")
                            return
                        buffer.extend(chunk)
                        if not message.get("more_body", False):
                            break
            except TimeoutError:
                await reject(408, "Request body timed out")
                return
            if lengths and int(lengths[0]) != len(buffer):
                await reject(400, "Invalid Content-Length")
                return
            delivered = False

            async def replay() -> Message:
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": bytes(buffer)}
                return await receive()

            async def no_store(message: Message) -> None:
                if message["type"] == "http.response.start":
                    headers = [
                        (key, value)
                        for key, value in message.get("headers", [])
                        if key.lower() != b"cache-control"
                    ]
                    message = dict(
                        message, headers=headers + [(b"cache-control", b"no-store")]
                    )
                await send(message)

            await self.app(scope, replay, no_store)
        finally:
            self.slots.release()
