"""Phase 6 serving app: `/health`, `/predict`, `/explain`.

Replaces the legacy ``phishnet.api`` (hard-vote urlset ensemble, MongoDB
logging, `/report`). Tier 1 is the Phase 3 row (a) LightGBM
(:class:`phishnet.serving.tier1.Tier1Servable`). In-band rows may run Tier 2
through an injected provider; the disposition mapping is fail-closed
(:mod:`phishnet.serving.cascade`). Shortener URLs are resolved before
scoring (:mod:`phishnet.serving.shortener`); an unresolved shortener is
``can't assess`` with no verdict score.

The `/explain` endpoint returns native tree SHAP for the scoring model, so
the old 501 path retires. Thresholds are read from the service by the
client (``/health`` and every ``/predict``); the extension never hard-codes
them.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any, Protocol
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, HttpUrl

from phishnet.serving import shortener
from phishnet.serving.cascade import Decision, Tier2Outcome, decide
from phishnet.serving.shortener import Resolution
from phishnet.serving.tier1 import Tier1Servable
from phishnet.serving.tier2 import provider_from_env

Resolver = Callable[[str], Resolution]

logger = logging.getLogger("phishnet.serving")
# Emit the structured decision line even under uvicorn's logging config, which
# does not install a root handler for application loggers.
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


class Tier2Provider(Protocol):
    """A Tier-2 provider judges one URL, structurally."""

    def judge(self, url: str) -> Tier2Outcome | None: ...


class PredictRequest(BaseModel):
    url: HttpUrl


class ExplainRequest(BaseModel):
    url: HttpUrl
    top_k: int = Field(default=10, ge=1)


def predict_one(
    url: str,
    *,
    tier1: Tier1Servable,
    resolver: Resolver | None,
    tier2: Tier2Provider | None,
    t_alert: float,
    lower_edge: float,
    tier2_floor: float | None = None,
    tier2_failure_floor: float | None = None,
    tier2_failure_policy: str = "closed",
) -> dict[str, Any]:
    """Core serving path for one URL (shared by the endpoint and tests).

    ``tier2_floor`` lowers the Tier-2 trigger below the registered band edge
    (testing/experimentation only; defaults to ``lower_edge``). It changes
    only *when* the LLM is asked, never the model or thresholds.
    """
    floor = lower_edge if tier2_floor is None else tier2_floor
    scored_url = url
    unresolved = False
    if resolver is not None and shortener.is_shortener(url):
        result = resolver(url)
        if not result.resolved:
            unresolved = True
        else:
            assert result.final_url is not None
            scored_url = result.final_url

    tier1_score: float | None = None
    outcome: Tier2Outcome | None = None
    if not unresolved:
        tier1_score = tier1.score_one(scored_url)
        # Tier 2 runs only for rows at/above the floor (registered band edge
        # by default): rows below it already have a disposition, and a live
        # provider call for them would be pure waste.
        if tier2 is not None and floor <= tier1_score < t_alert:
            outcome = tier2.judge(scored_url)

    decision: Decision = decide(
        tier1_score,
        outcome,
        t_alert=t_alert,
        lower_edge=floor,
        unresolved=unresolved,
        no_verdict_reason=(
            "tier2_no_verdict" if tier2 is not None else "tier2_not_configured"
        ),
        failure_floor=tier2_failure_floor,
        failure_policy=tier2_failure_policy,
    )
    payload: dict[str, Any] = {
        "url": url,
        "scored_url": scored_url,
        "disposition": decision.disposition,
        "score": decision.score,
        "reason": decision.reason,
        "in_band": decision.in_band,
        "tier1_score": tier1_score,
        "tier2_floor": floor,
        "tier2_failure_floor": tier2_failure_floor,
        "tier2_failure_policy": tier2_failure_policy,
        "tier2_mode": getattr(tier2, "mode", "configured")
        if tier2 is not None
        else "disabled",
        "tier2": None
        if outcome is None
        else {
            "kind": outcome.kind,
            "reason": outcome.reason,
            "trigger_type": outcome.trigger_type,
            "trigger_match": outcome.trigger_match,
        },
        "model_hash": tier1.model_hash,
        "thresholds_source": tier1.thresholds_source,
    }
    return payload


def _log_decision(payload: dict[str, Any]) -> None:
    """One structured JSON line per decision (observability; no payloads).

    ``trigger_match`` breaks a failure down to the exact token/status that
    produced it, so an over-indexing marker (e.g. a WAF token firing on benign
    traffic) shows up in the logs instead of accumulating silently.
    """
    tier2 = payload.get("tier2") or {}
    host = urlsplit(str(payload.get("scored_url") or payload.get("url", ""))).netloc
    logger.info(
        json.dumps(
            {
                "event": "predict",
                "outcome": payload.get("disposition"),
                "reason": payload.get("reason"),
                "tier1_score": payload.get("tier1_score"),
                "in_band": payload.get("in_band"),
                "tier2_kind": tier2.get("kind"),
                "tier2_reason": tier2.get("reason"),
                "trigger_type": tier2.get("trigger_type"),
                "trigger_match": tier2.get("trigger_match"),
                "host": host,
            },
            sort_keys=True,
        )
    )


def create_app(
    *,
    servable: Tier1Servable | None = None,
    tier2: Tier2Provider | None = None,
    resolver: Resolver | None = None,
    extension_id: str | None = None,
    tier2_floor: float | None = None,
    tier2_failure_floor: float | None = None,
    tier2_failure_policy: str | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
        # Startup verification lives in Tier1Servable: model/column SHA256 vs
        # model_manifest.json and thresholds vs reports/phase4.json, refusing
        # on mismatch (no degraded mode).
        app.state.tier1 = servable if servable is not None else Tier1Servable()
        app.state.tier2 = tier2
        app.state.resolver = resolver if resolver is not None else shortener.resolve
        app.state.tier2_mode = (
            getattr(tier2, "mode", "configured") if tier2 is not None else "disabled"
        )
        # Tier-2 trigger floor: explicit arg > env > registered lower_edge.
        env_floor = os.getenv("PHISHNET_TIER2_FLOOR")
        if tier2_floor is not None:
            app.state.tier2_floor = float(tier2_floor)
        elif env_floor:
            app.state.tier2_floor = float(env_floor)
        else:
            app.state.tier2_floor = app.state.tier1.thresholds["lower_edge"]
        # Risk-graded fail-closed floor (T2-9): unset => registered behavior
        # (every Tier-2 failure alerts).
        env_fail_floor = os.getenv("PHISHNET_TIER2_FAILURE_FLOOR")
        if tier2_failure_floor is not None:
            app.state.tier2_failure_floor = float(tier2_failure_floor)
        elif env_fail_floor:
            app.state.tier2_failure_floor = float(env_fail_floor)
        else:
            app.state.tier2_failure_floor = None
        # Failure disposition policy: closed (registered) | graded | mechanism.
        env_fail_policy = os.getenv("PHISHNET_TIER2_FAILURE_POLICY")
        if tier2_failure_policy is not None:
            app.state.tier2_failure_policy = tier2_failure_policy
        elif env_fail_policy:
            app.state.tier2_failure_policy = env_fail_policy
        else:
            app.state.tier2_failure_policy = "closed"
        yield

    app = FastAPI(title="PhishNet serving (Phase 6)", lifespan=lifespan)

    # CORS: localhost + Chromium extensions only; no wildcard, no credentials.
    # Web pages (https://*) stay blocked. Extension IDs are pinned when
    # PHISHNET_EXTENSION_ID holds one (or a comma-separated list); when it is
    # unset or "*", any 32-char Chromium extension origin matches, so a newly
    # published Web Store ID works without a backend redeploy
    # (docs/chrome-extension-id-cors.md).
    origins = ["http://localhost:8000", "http://127.0.0.1:8000"]
    ext_raw = extension_id or os.getenv("PHISHNET_EXTENSION_ID", "")
    allow_origin_regex = None
    if ext_raw and ext_raw.strip().lower() not in ("*", "any", "all"):
        for ext in [e.strip() for e in ext_raw.split(",") if e.strip()]:
            origins.append(f"chrome-extension://{ext}")
    else:
        allow_origin_regex = r"chrome-extension://[a-z]{32}"
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_origin_regex=allow_origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        tier1: Tier1Servable = request.app.state.tier1
        return {
            "status": "ok",
            "model_hash": tier1.model_hash,
            "columns_hash": tier1.columns_hash,
            "n_columns": len(tier1.columns),
            "thresholds": tier1.thresholds,
            "thresholds_source": tier1.thresholds_source,
            "tier2_mode": request.app.state.tier2_mode,
            "tier2_daily_limit": getattr(request.app.state.tier2, "daily_limit", None),
            "tier2_minute_limit": getattr(
                request.app.state.tier2, "minute_limit", None
            ),
            "tier2_floor": request.app.state.tier2_floor,
            "tier2_failure_floor": request.app.state.tier2_failure_floor,
            "tier2_failure_policy": request.app.state.tier2_failure_policy,
        }

    @app.post("/predict")
    def predict_url(request: Request, body: PredictRequest) -> dict[str, Any]:
        tier1: Tier1Servable = request.app.state.tier1
        payload = predict_one(
            str(body.url),
            tier1=tier1,
            resolver=request.app.state.resolver,
            tier2=request.app.state.tier2,
            t_alert=tier1.thresholds["t_alert"],
            lower_edge=tier1.thresholds["lower_edge"],
            tier2_floor=request.app.state.tier2_floor,
            tier2_failure_floor=request.app.state.tier2_failure_floor,
            tier2_failure_policy=request.app.state.tier2_failure_policy,
        )
        _log_decision(payload)
        return payload

    @app.post("/explain")
    def explain_url(request: Request, body: ExplainRequest) -> dict[str, Any]:
        tier1: Tier1Servable = request.app.state.tier1
        try:
            attribution = tier1.explain_one(str(body.url), top_k=body.top_k)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {
            "url": str(body.url),
            "model_hash": tier1.model_hash,
            "attribution": attribution,
        }

    return app


app = create_app(tier2=provider_from_env())
