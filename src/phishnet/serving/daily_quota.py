"""Durable reservation gate for the public Tier 2 service.

One private GCS object's custom metadata is the shared state. Conditional
metadata updates (generation AND metageneration) serialize reservations
across revisions and instances. Reserve before fetching, never refund, and
never retry a Groq request. Missing/corrupt state or an ambiguous write
denies the call. No URL, prompt, key or user data is stored.

The rolling windows include the maximum delay between reservation and
dispatch, so a reservation cannot be used after its short lease expires.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable
from urllib.parse import quote

import requests

DAILY_LIMIT = 100
MINUTE_LIMIT = 10
LEASE_SECONDS = 30
DAY_WINDOW = 86400 + LEASE_SECONDS
MINUTE_WINDOW = 60 + LEASE_SECONDS
OBJECT_NAME = "tier2-quota-v1.json"
METADATA_KEY = "phishnet-attempts"
_METADATA = (
    "http://metadata.google.internal/computeMetadata/v1/"
    "instance/service-accounts/default"
)
_HEADERS = {"Metadata-Flavor": "Google"}


def cloudrun_id_token(audience: str) -> str:
    response = requests.get(
        f"{_METADATA}/identity",
        params={"audience": audience, "format": "full"},
        headers=_HEADERS,
        timeout=3,
        allow_redirects=False,
    )
    response.raise_for_status()
    if response.status_code != 200 or not response.text.strip():
        raise ValueError("identity token unavailable")
    return response.text.strip()


class GCSQuota:
    """Return (permit expiration, reason); expiration is None on denial."""

    daily_limit = DAILY_LIMIT
    minute_limit = MINUTE_LIMIT

    def __init__(self, bucket: str, *, clock: Callable[[], float] = time.time) -> None:
        if not bucket or "/" in bucket:
            raise ValueError("a dedicated GCS quota bucket is required")
        self._url = (
            "https://storage.googleapis.com/storage/v1/b/"
            f"{quote(bucket, safe='')}/o/{quote(OBJECT_NAME, safe='')}"
        )
        self._clock = clock
        self._lock = threading.Lock()
        self._token = ""
        self._token_expiry = 0.0
        self._deny_until = 0.0
        self._deny_reason = ""

    def _auth(self) -> dict[str, str]:
        now = self._clock()
        if not self._token or now >= self._token_expiry:
            response = requests.get(
                f"{_METADATA}/token",
                headers=_HEADERS,
                timeout=3,
                allow_redirects=False,
            )
            response.raise_for_status()
            if response.status_code != 200:
                raise ValueError("access token unavailable")
            body = response.json()
            self._token = str(body["access_token"])
            self._token_expiry = now + max(0, int(body["expires_in"]) - 60)
            if not self._token:
                raise ValueError("empty access token")
        return {"Authorization": f"Bearer {self._token}"}

    def _deny(self, reason: str, until: float) -> tuple[None, str]:
        self._deny_until = until
        self._deny_reason = reason
        return None, reason

    def acquire(self) -> tuple[float | None, str]:
        with self._lock:
            now = self._clock()
            if now < self._deny_until:
                return None, self._deny_reason
            try:
                headers = self._auth()
                for _ in range(3):
                    response = requests.get(
                        self._url,
                        headers=headers,
                        timeout=3,
                        params={"fields": "generation,metageneration,metadata"},
                        allow_redirects=False,
                    )
                    response.raise_for_status()
                    if response.status_code != 200:
                        raise ValueError("quota state unavailable")
                    state = response.json()
                    stamps = json.loads(state["metadata"][METADATA_KEY])
                    now = self._clock()
                    if not isinstance(stamps, list) or any(
                        type(t) not in (int, float)
                        or not math.isfinite(t)
                        or t > now + LEASE_SECONDS
                        for t in stamps
                    ):
                        raise ValueError("invalid quota state")
                    active = sorted(t for t in stamps if t > now - DAY_WINDOW)
                    recent = [t for t in active if t > now - MINUTE_WINDOW]
                    if len(active) >= DAILY_LIMIT:
                        return self._deny(
                            "quota_daily", active[-DAILY_LIMIT] + DAY_WINDOW
                        )
                    if len(recent) >= MINUTE_LIMIT:
                        return self._deny(
                            "quota_minute", recent[-MINUTE_LIMIT] + MINUTE_WINDOW
                        )
                    updated = requests.patch(
                        self._url,
                        headers=headers,
                        params={
                            "ifGenerationMatch": state["generation"],
                            "ifMetagenerationMatch": state["metageneration"],
                        },
                        json={
                            "metadata": {
                                **state["metadata"],
                                METADATA_KEY: json.dumps([*active, now]),
                            }
                        },
                        timeout=3,
                        allow_redirects=False,
                    )
                    if updated.status_code == 412:
                        # Another instance won; re-read rather than overwrite.
                        continue
                    updated.raise_for_status()
                    if updated.status_code != 200:
                        raise ValueError("quota reservation unconfirmed")
                    return now + LEASE_SECONDS, ""
            except (requests.RequestException, KeyError, TypeError, ValueError):
                pass
            # A timeout could mean the reservation committed. Do not dispatch.
            return self._deny("quota_unavailable", self._clock() + 60)
