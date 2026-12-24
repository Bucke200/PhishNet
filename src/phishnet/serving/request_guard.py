"""Bound public API work before JSON parsing or model inference."""

from __future__ import annotations

import re
import threading

import anyio
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_BODY_BYTES = 16 * 1024
MAX_IN_FLIGHT = 16
BODY_TIMEOUT_SECONDS = 5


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
    ) -> None:
        self.app = app
        self.origins = frozenset(origins)
        self.regex = re.compile(origin_regex) if origin_regex else None
        self.slots = threading.BoundedSemaphore(max_in_flight)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].rstrip("/") not in ("/predict", "/explain")
        ):
            await self.app(scope, receive, send)
            return

        async def reject(status: int, detail: str) -> None:
            headers = {"Retry-After": "1"} if status == 429 else None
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

            await self.app(scope, replay, send)
        finally:
            self.slots.release()
