"""Tier-2 static HTML fetcher for public, vetted destinations only."""

from __future__ import annotations

import http.client
import os
import re
import socket
import ssl
import time
from dataclasses import dataclass, field
from urllib.parse import urljoin

from fastapi import FastAPI
from pydantic import BaseModel, HttpUrl

from phishnet import safe_http
from phishnet.serving.request_guard import RequestGuard
from phishnet.snapshot.extract import canonical_extract

UA = "PhishNet-phase6-fetcher/1.0 (+research; single fetch)"
# Origin fetch budget: an origin that has not answered in this long is dead,
# tarpitting, or down (distinct from the provider->fetcher RPC timeout).
TIMEOUT_S = float(os.getenv("PHISHNET_FETCH_TIMEOUT", "8"))
RENDER = False
MAX_REDIRECTS = 5
MAX_HTML_BYTES = 512 * 1024

# WAF / bot-wall interstitials: Cloudflare, Akamai, DataDome and
# PerimeterX/HUMAN return HTTP 200 with a JS challenge, so the status check
# cannot catch them. A title alone misses interstitials whose title is the
# origin domain or empty (Cloudflare "Under Attack", DataDome, PerimeterX),
# so the visible text and the challenge-specific script/iframe tokens are
# checked too. A challenge page is classified `blocked`, never handed to the
# LLM as page content.
CHALLENGE_TEXT_MARKERS = (
    "just a moment",
    "attention required",
    "suspected phishing",
    "checking if the site connection is secure",
    "enable javascript and cookies to continue",
    "verify you are human",
    "verifying you are human",
    "checking your browser",
    "please wait while we verify",
    "you have been blocked",
    "ddos protection by cloudflare",
    "performance & security by cloudflare",
)
CHALLENGE_HTML_MARKERS = (
    "cf-browser-verification",
    "challenge-platform",
    "__cf_chl",
    "cf_chl_opt",
    "captcha-delivery.com",  # DataDome challenge iframe
    "px-captcha",  # PerimeterX / HUMAN challenge
)
# Akamai's reference structure is unambiguous, unlike the loose "Reference #"
# / "Access Denied" text that generic application 403s also carry.
AKAMAI_REFERENCE_RE = re.compile(
    r"reference\s*#\s*[0-9a-f]{1,4}\.[0-9a-f]{1,32}\.[0-9a-f]{1,32}", re.IGNORECASE
)
# Cloudflare Access / Zero Trust identity gates are authentication state
# machines, not phishing pages. Detected via the Access gate path only; IdP
# host strings are deliberately not used (phishing pages reference them too).
AUTH_GATEWAY_HTML_MARKERS = ("/cdn-cgi/access/",)

app = FastAPI(title="PhishNet fetcher (Phase 6)")
# Defense in depth behind IAM; even trusted callers cannot exhaust this worker.
app.add_middleware(
    RequestGuard, origins=[], origin_regex=None, max_in_flight=4, paths=("/fetch",)
)


class FetchRequest(BaseModel):
    url: HttpUrl


@dataclass(frozen=True)
class FetchResult:
    """Outcome of one fetch attempt, target-side only."""

    ok: bool
    final_url: str | None = None
    html: str | None = None
    error: str = ""
    status_code: int | None = None
    detail: str = ""
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BlockHit:
    """A WAF/bot-wall interstitial match and where it was found."""

    marker: str
    trigger_type: str  # "text_token" | "html_token" | "header"


def block_error(
    title: str,
    visible_text: str = "",
    html: str = "",
    headers: dict[str, str] | None = None,
) -> BlockHit | None:
    """Return the matching interstitial, or None for a normal page.

    Header signals (``cf-mitigated: challenge``) are checked first, then the
    title/visible text for human-facing challenge phrases, then the raw HTML
    for challenge-specific script/iframe tokens (a bare
    ``datadome``/``perimeterx`` script reference is deliberately not used: a
    protected page that passed the check still carries it).
    """
    hdrs = {k.lower(): v for k, v in (headers or {}).items()}
    if hdrs.get("cf-mitigated", "").lower() == "challenge":
        return BlockHit("cf-mitigated", "header")
    haystack = f"{title}\n{visible_text}"
    low = haystack.lower()
    for marker in CHALLENGE_TEXT_MARKERS:
        if marker in low:
            return BlockHit(marker, "text_token")
    if AKAMAI_REFERENCE_RE.search(haystack):
        return BlockHit("akamai_reference", "text_token")
    low_html = (html or "").lower()
    for marker in CHALLENGE_HTML_MARKERS:
        if marker in low_html:
            return BlockHit(marker, "html_token")
    return None


def auth_gateway_error(html: str) -> str | None:
    """Return the marker if the page is a Cloudflare Access identity gate."""
    low_html = (html or "").lower()
    for marker in AUTH_GATEWAY_HTML_MARKERS:
        if marker in low_html:
            return marker
    return None


def trigger_for(error: str, status_code: int | None) -> tuple[str, str]:
    """Classify a non-block failure as (trigger_type, trigger_match)."""
    if error in ("http_403", "http_404", "http_5xx"):
        return "status", str(status_code) if status_code is not None else error
    if error in ("dns", "refused", "tls", "origin_timeout", "other"):
        return "network", error
    return "internal", error


def classify_connection_error(message: str) -> str:
    """Map a requests `ConnectionError` message to `dns` or `refused`."""
    low = message.lower()
    if any(
        key in low
        for key in (
            "failed to resolve",
            "name resolution",
            "getaddrinfo",
            "name or service not known",
            "nodename nor servname",
        )
    ):
        return "dns"
    return "refused"


def classify_playwright_error(message: str) -> str | None:
    """Map a Playwright navigation error to a mechanism, or None (unknown)."""
    low = message.lower()
    if "err_name_not_resolved" in low:
        return "dns"
    if any(
        key in low
        for key in (
            "err_connection_refused",
            "err_connection_reset",
            "err_connection_closed",
        )
    ):
        return "refused"
    if "err_connection_timed_out" in low or "err_timed_out" in low or "timeout" in low:
        return "origin_timeout"
    if "err_cert" in low or "ssl" in low or "certificate" in low:
        return "tls"
    return None


def _status_error(status: int) -> FetchResult | None:
    if status in (401, 403):
        return FetchResult(
            False, error="http_403", status_code=status, detail=f"http {status}"
        )
    if status == 404:
        return FetchResult(
            False, error="http_404", status_code=status, detail="http 404"
        )
    if status >= 500:
        return FetchResult(
            False, error="http_5xx", status_code=status, detail=f"http {status}"
        )
    return None


def fetch_page(url: str, timeout: float = TIMEOUT_S) -> FetchResult:
    """Fetch only static HTML from vetted public destinations, hop by hop."""
    deadline = time.monotonic() + timeout
    current = url
    seen: set[str] = set()
    for _ in range(MAX_REDIRECTS + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return FetchResult(False, error="origin_timeout")
        if current in seen:
            return FetchResult(False, error="unsafe_target", detail="redirect loop")
        seen.add(current)
        try:
            response = safe_http.get(current, remaining, user_agent=UA)
            try:
                status = response.status_code
                headers = response.headers
                if status in (301, 302, 303, 307, 308):
                    location = headers.get("location")
                    if not location:
                        return FetchResult(False, error="other", status_code=status)
                    current = urljoin(current, location)
                    continue
                failure = _status_error(status)
                if failure is not None:
                    return FetchResult(
                        False,
                        final_url=current,
                        error=failure.error,
                        status_code=status,
                        detail=failure.detail,
                        headers=headers,
                    )
                if not 200 <= status < 300:
                    return FetchResult(False, error="other", status_code=status)
                content_type = headers.get("content-type", "").lower()
                if content_type and not (
                    content_type.startswith("text/html")
                    or content_type.startswith("application/xhtml+xml")
                ):
                    return FetchResult(False, error="uninspectable", detail="non-HTML")
                html = response.read_limited(MAX_HTML_BYTES, deadline).decode(
                    "utf-8", errors="replace"
                )
                return FetchResult(
                    True, current, html, status_code=status, headers=headers
                )
            finally:
                response.close()
        except safe_http.UnsafeTarget:
            return FetchResult(
                False, error="unsafe_target", detail="destination denied"
            )
        except safe_http.BodyLimit:
            return FetchResult(False, error="uninspectable", detail="response limit")
        except socket.gaierror:
            return FetchResult(False, error="dns")
        except ssl.SSLError:
            return FetchResult(False, error="tls")
        except TimeoutError:
            return FetchResult(False, error="origin_timeout")
        except (OSError, http.client.HTTPException, ValueError):
            return FetchResult(False, error="other")
    return FetchResult(False, error="unsafe_target", detail="redirect limit")


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "render": RENDER,
        "timeout_s": TIMEOUT_S,
        "security_mode": "public_ipv4_pinned_static",
    }


@app.post("/fetch")
def fetch(body: FetchRequest) -> dict[str, object]:
    url = str(body.url)
    result = fetch_page(url)
    if not result.ok or result.html is None:
        error = result.error or "other"
        trigger_type, trigger_match = trigger_for(error, result.status_code)
        return {
            "ok": False,
            "url": url,
            "stage": "origin_fetch",
            "error": error,
            "status_code": result.status_code,
            "trigger_type": trigger_type,
            "trigger_match": trigger_match,
            "detail": result.detail,
        }
    extract = canonical_extract(result.html, result.final_url or url)
    gateway = auth_gateway_error(result.html or "")
    if gateway is not None:
        return {
            "ok": False,
            "url": url,
            "stage": "origin_fetch",
            "error": "auth_gateway",
            "status_code": result.status_code,
            "trigger_type": "auth_gateway",
            "trigger_match": gateway,
            "detail": f"auth gateway: {gateway}",
        }
    hit = block_error(
        str(extract.get("title", "")),
        str(extract.get("visible_text", "")),
        result.html or "",
        result.headers,
    )
    if hit is not None:
        return {
            "ok": False,
            "url": url,
            "stage": "origin_fetch",
            "error": "blocked",
            "status_code": result.status_code,
            "trigger_type": hit.trigger_type,
            "trigger_match": hit.marker,
            "detail": f"block interstitial: {hit.marker}",
        }
    if not extract.get("visible_text") and not extract.get("forms"):
        return {
            "ok": False,
            "url": url,
            "stage": "origin_fetch",
            "error": "uninspectable",
            "status_code": result.status_code,
            "trigger_type": "internal",
            "trigger_match": "empty_static_extract",
            "detail": "page has no inspectable static content",
        }
    return {
        "ok": True,
        "url": url,
        "final_url": result.final_url,
        "extract": extract,
    }
