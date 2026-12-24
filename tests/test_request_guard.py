"""Public request budget and privacy regression tests; no external calls."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from phishnet.serving.app import _log_decision, create_app
from phishnet.serving.request_guard import MAX_BODY_BYTES, RateBudget, RequestGuard
from phishnet.serving.shortener import Resolution


class StubTier1:
    thresholds = {"t_alert": 0.9, "lower_edge": 0.65}
    model_hash = "a" * 64
    thresholds_source = "test"

    def score_one(self, url: str) -> float:
        return 0.3


@pytest.fixture
def guarded() -> Iterator[TestClient]:
    app = create_app(
        servable=StubTier1(),  # type: ignore[arg-type]
        extension_id="abcdefghijklmnopabcdefghijklmnop",
        resolver=lambda url: Resolution(url, 0, ""),
    )
    with TestClient(app) as client:
        yield client


def test_allowed_extension_and_cli_keep_working(guarded: TestClient) -> None:
    payload = {"url": "https://example.com/"}
    assert guarded.post("/predict", json=payload).status_code == 200
    assert (
        guarded.post(
            "/predict",
            json=payload,
            headers={"Origin": "chrome-extension://abcdefghijklmnopabcdefghijklmnop"},
        ).status_code
        == 200
    )


def test_foreign_browser_origin_rejected(guarded: TestClient) -> None:
    response = guarded.post(
        "/predict",
        json={"url": "https://example.com/"},
        headers={"Origin": "https://unrelated.example"},
    )
    assert response.status_code == 403


@pytest.mark.parametrize("endpoint", ["/predict", "/explain"])
def test_oversized_json_rejected(guarded: TestClient, endpoint: str) -> None:
    response = guarded.post(endpoint, json={"url": "x" * MAX_BODY_BYTES})
    assert response.status_code == 413


def test_chunked_oversized_body_rejected(guarded: TestClient) -> None:
    def chunks() -> Iterator[bytes]:
        yield b"a" * MAX_BODY_BYTES
        yield b"b"

    response = guarded.post(
        "/predict", content=chunks(), headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 413


def test_explain_top_k_is_bounded(guarded: TestClient) -> None:
    response = guarded.post(
        "/explain", json={"url": "https://example.com/", "top_k": 80}
    )
    assert response.status_code == 422


def test_concurrency_slot_denial_and_release() -> None:
    app = create_app(
        servable=StubTier1(),  # type: ignore[arg-type]
        resolver=lambda url: Resolution(url, 0, ""),
    )
    guard = RequestGuard(app, origins=[], origin_regex=None, max_in_flight=1)
    with TestClient(guard) as client:
        assert guard.slots.acquire(blocking=False)
        response = client.post("/predict", json={"url": "https://example.com/"})
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "1"
        guard.slots.release()
        assert (
            client.post("/predict", json={"url": "https://example.com/"}).status_code
            == 200
        )
        assert guard.slots.acquire(blocking=False)
        guard.slots.release()


def test_decision_logs_exclude_host_and_raw_match(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="phishnet.serving"):
        _log_decision(
            {
                "url": "https://private.example/secret",
                "disposition": "can't assess",
                "tier2": {
                    "kind": "failure",
                    "reason": "blocked",
                    "trigger_match": "secret",
                },
            }
        )
    record = json.loads(caplog.records[-1].message)
    assert record["tier2_kind"] == "failure"
    assert "host" not in record
    assert "trigger_match" not in record
    assert "private.example" not in caplog.text


def test_rate_budget_refills_and_bounds_burst() -> None:
    now = [0.0]
    rate = RateBudget(60, 2, lambda: now[0])
    assert [rate.admit() for _ in range(3)] == [0, 0, 1]
    now[0] = 0.5
    assert rate.admit() == 1
    now[0] = 1
    assert rate.admit() == 0
    now[0] = 100
    assert [rate.admit() for _ in range(3)] == [0, 0, 1]


def test_rate_shared_across_api_paths_and_released_on_rejection() -> None:
    app = create_app(
        servable=StubTier1(),  # type: ignore[arg-type]
        resolver=lambda url: Resolution(url, 0, ""),
    )
    now = [0.0]
    guard = RequestGuard(
        app,
        origins=[],
        origin_regex=None,
        per_minute=60,
        burst=1,
        clock=lambda: now[0],
    )
    with TestClient(guard) as client:
        payload = {"url": "https://example.com/"}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        response = client.post("/explain", json=payload)
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "1"
        assert response.headers["Cache-Control"] == "no-store"
        now[0] = 1
        assert client.post("/predict", json=payload).status_code == 200
