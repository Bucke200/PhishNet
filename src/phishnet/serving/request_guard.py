"""Compatibility imports for the shared HTTP request guard."""

from phishnet.request_guard import (
    BODY_TIMEOUT_SECONDS,
    MAX_BODY_BYTES,
    MAX_IN_FLIGHT,
    REQUEST_BURST,
    REQUESTS_PER_MINUTE,
    RateBudget,
    RequestGuard,
)

__all__ = [
    "BODY_TIMEOUT_SECONDS",
    "MAX_BODY_BYTES",
    "MAX_IN_FLIGHT",
    "REQUEST_BURST",
    "REQUESTS_PER_MINUTE",
    "RateBudget",
    "RequestGuard",
]
