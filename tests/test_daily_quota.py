"""No real cloud/LLM calls: shared quota and protected-fetcher contract."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
import requests

from phishnet.llm.client import Judgment
from phishnet.serving import tier2
from phishnet.serving.cascade import Tier2Outcome, decide
from phishnet.serving.daily_quota import DAY_WINDOW, METADATA_KEY, GCSQuota


class Response:
    def __init__(self, code: int, body: Any) -> None:
        self.status_code = code
        self.body = body

    def json(self) -> Any:
        return self.body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeGCS:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.lock = threading.Lock()
        self.now = 100_000.0
        self.stamps: list[float] = []
        self.meta = 1
        self.writes = 0
        self.fail = False
        self.conflict_once = False
        self.ambiguous = False
        monkeypatch.setattr(requests, "get", self.get)
        monkeypatch.setattr(requests, "patch", self.patch)

    def quota(self) -> GCSQuota:
        return GCSQuota("private-quota", clock=lambda: self.now)

    def get(self, url: str, **kwargs: Any) -> Response:
        if url.endswith("/token"):
            return Response(200, {"access_token": "test", "expires_in": 3600})
        if self.fail:
            return Response(403, {})
        with self.lock:
            return Response(
                200,
                {
                    "generation": "1",
                    "metageneration": str(self.meta),
                    "metadata": {METADATA_KEY: json.dumps(self.stamps)},
                },
            )

    def patch(self, url: str, **kwargs: Any) -> Response:
        del url
        with self.lock:
            assert kwargs["params"]["ifGenerationMatch"] == "1"
            if self.conflict_once:
                self.conflict_once = False
                self.stamps.append(self.now)
                self.meta += 1
                return Response(412, {})
            if kwargs["params"]["ifMetagenerationMatch"] != str(self.meta):
                return Response(412, {})
            self.stamps = json.loads(kwargs["json"]["metadata"][METADATA_KEY])
            self.meta += 1
            self.writes += 1
            if self.ambiguous:
                raise requests.Timeout()
            return Response(200, {})


def test_200_cap_shared_and_restart_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    store = FakeGCS(monkeypatch)
    a, b = store.quota(), store.quota()
    for i in range(200):
        # All 200 requests share one rolling daily counter, even in a burst.
        store.now += 0.01
        assert (a if i % 2 else b).acquire()[0] is not None
    assert store.quota().acquire() == (None, "quota_daily")
    assert store.writes == 200
    store.now += DAY_WINDOW + 1
    assert store.quota().acquire()[0] is not None


def test_concurrent_instances_respect_last_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeGCS(monkeypatch)
    store.stamps = [store.now - 1000.0] * 199
    workers = [store.quota() for _ in range(20)]
    with ThreadPoolExecutor(max_workers=20) as pool:
        outcomes = list(pool.map(lambda q: q.acquire(), workers))
    assert sum(p is not None for p, _ in outcomes) == 1
    assert len(store.stamps) == 200


def test_existing_100_reservations_survive_limit_increase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeGCS(monkeypatch)
    store.stamps = [store.now - 1000.0] * 100
    for _ in range(100):
        assert store.quota().acquire()[0] is not None
    assert store.quota().acquire() == (None, "quota_daily")
    assert len(store.stamps) == 200


def test_conflict_rereads_without_overwriting(monkeypatch: pytest.MonkeyPatch) -> None:
    store = FakeGCS(monkeypatch)
    store.stamps = [store.now - 1000.0] * 199
    store.conflict_once = True
    assert store.quota().acquire() == (None, "quota_daily")
    assert len(store.stamps) == 200
    assert store.writes == 0


def test_ambiguous_write_and_missing_permission_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeGCS(monkeypatch)
    store.ambiguous = True
    assert store.quota().acquire() == (None, "quota_unavailable")
    assert len(store.stamps) == 1  # do not refund an unknown commit
    store.fail = True
    assert store.quota().acquire() == (None, "quota_unavailable")


class FixedQuota:
    daily_limit = 200

    def __init__(self, deadline: float | None, reason: str = "") -> None:
        self.deadline = deadline
        self.reason = reason

    def acquire(self) -> tuple[float | None, str]:
        return self.deadline, self.reason


@pytest.mark.parametrize("policy", ["closed", "graded", "mechanism"])
def test_quota_denial_skips_fetch_and_never_labels_safe(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("No network or Groq call permitted")

    monkeypatch.setattr(requests, "post", forbidden)
    monkeypatch.setattr(tier2, "judge", forbidden)
    provider = tier2.LiveTier2Provider(
        "https://fetcher.run.app/fetch",
        "test",
        quota=FixedQuota(None, "quota_daily"),  # type: ignore[arg-type]
        fetcher_audience="https://fetcher.run.app",
    )
    outcome = provider.judge("https://example.test/")
    assert outcome == Tier2Outcome("skipped", "quota_daily")
    decision = decide(
        0.8, outcome, t_alert=0.92, lower_edge=0.65, failure_policy=policy
    )
    assert decision.disposition == "can't assess"
    assert decision.score is None


@pytest.mark.parametrize("status", [200, 429, 503, -1])
def test_admitted_request_is_authenticated_and_never_retried(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    calls = []
    monkeypatch.setattr(tier2, "cloudrun_id_token", lambda audience: "id-token")

    def fetch(*args: Any, **kwargs: Any) -> Response:
        assert args[0] == "https://fetcher.run.app/fetch"
        assert kwargs["headers"] == {"Authorization": "Bearer id-token"}
        assert kwargs["allow_redirects"] is False
        return Response(200, {"ok": True, "extract": {"visible_text": "hello"}})

    def fake_judge(*args: Any, **kwargs: Any) -> tuple[dict, Judgment]:
        calls.append(kwargs)
        assert kwargs["dispatch_deadline"] > time.time()
        return {}, Judgment(
            ok=status == 200,
            parsed={"verdict": "benign"} if status == 200 else None,
            fingerprint=None,
            usage={},
            latency_ms=0,
            status=status,
        )

    monkeypatch.setattr(requests, "post", fetch)
    monkeypatch.setattr(tier2, "judge", fake_judge)
    provider = tier2.LiveTier2Provider(
        "https://fetcher.run.app/fetch",
        "test",
        quota=FixedQuota(time.time() + 30),  # type: ignore[arg-type]
        fetcher_audience="https://fetcher.run.app",
    )
    outcome = provider.judge("https://example.test/")
    assert len(calls) == 1
    assert outcome is not None
    assert outcome.kind == (
        "benign" if status == 200 else "skipped" if status == 429 else "failure"
    )


def test_cloud_run_cannot_start_uncapped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("K_SERVICE", "phishnet-serving")
    monkeypatch.setenv("PHISHNET_TIER2_MODE", "live")
    with pytest.raises(RuntimeError, match="capped"):
        tier2.provider_from_env()


def test_capped_predict_and_health_entrypoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from phishnet.serving.app import create_app
    from phishnet.serving.shortener import Resolution

    class StubTier1:
        model_hash = "a" * 64
        columns_hash = "b" * 64
        columns = ["one"]
        thresholds_source = "test"
        thresholds = {"t_alert": 0.92, "lower_edge": 0.65}

        def score_one(self, url: str) -> float:
            return 0.80

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Exhausted quota must not contact the fetcher or LLM")

    monkeypatch.setattr(requests, "post", forbidden)
    provider = tier2.LiveTier2Provider(
        "https://fetcher.run.app/fetch",
        "test",
        quota=FixedQuota(None, "quota_daily"),  # type: ignore[arg-type]
        fetcher_audience="https://fetcher.run.app",
    )
    app = create_app(
        servable=StubTier1(),  # type: ignore[arg-type]
        tier2=provider,
        resolver=lambda u: Resolution(u, 0, ""),
    )
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["tier2_mode"] == "capped"
        assert health["tier2_daily_limit"] == 200
        assert health["tier2_minute_limit"] is None
        result = client.post("/predict", json={"url": "https://example.test/"})
    assert result.status_code == 200
    assert result.json()["disposition"] == "can't assess"
    assert result.json()["tier2"]["reason"] == "quota_daily"


def test_expired_dispatch_never_goes_to_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from phishnet.llm.client import DispatchExpired, judge

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Expired lease must not dispatch")

    monkeypatch.setenv("PHISHNET_LLM_BUDGET_DIR", str(tmp_path))
    monkeypatch.setattr(requests, "post", forbidden)
    with pytest.raises(DispatchExpired):
        judge("test", "example.test", "text", dispatch_deadline=time.time() - 1)
