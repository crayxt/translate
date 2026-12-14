from __future__ import annotations

import json
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

DUMMY_API_KEY = "__DEBUG_CAPTURE_DUMMY_API_KEY__"

REDACTED_HEADER_NAMES = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "x-goog-api-key",
        "api-key",
    }
)

REDACTED_QUERY_PARAMS = frozenset(
    {
        "key",
        "api_key",
        "apikey",
    }
)


class _RequestCaptured(BaseException):
    """Internal control-flow signal raised after capturing an outgoing HTTP request."""


class HttpCaptureTransport(httpx.BaseTransport):
    """Synchronous httpx transport that records requests without performing network I/O."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        raise _RequestCaptured()


def sanitize_url(raw_url: str, *, secret_value: str = DUMMY_API_KEY) -> str:
    """Remove API-key query parameters from a URL."""
    parts = urlsplit(str(raw_url))
    if not parts.query:
        return str(raw_url)
    kept_params = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key.lower() not in REDACTED_QUERY_PARAMS and (not secret_value or secret_value not in value)
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(kept_params), parts.fragment))


def sanitize_headers(headers: httpx.Headers, *, secret_value: str = DUMMY_API_KEY) -> dict[str, str]:
    """Return HTTP headers with authentication and API-key entries removed."""
    cleaned: dict[str, str] = {}
    for key, value in headers.items():
        if key.lower() in REDACTED_HEADER_NAMES:
            continue
        if secret_value and secret_value in value:
            continue
        cleaned[key] = value
    return cleaned


def serialize_captured_request(
    request: httpx.Request,
    *,
    secret_value: str = DUMMY_API_KEY,
) -> dict[str, Any]:
    """Convert a captured httpx.Request into a JSON-serializable dict without API keys."""
    raw_bytes = request.content or b""
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    body: Any
    try:
        body = json.loads(raw_text) if raw_text else None
    except json.JSONDecodeError:
        body = raw_text

    return {
        "method": request.method,
        "url": sanitize_url(str(request.url), secret_value=secret_value),
        "headers": sanitize_headers(request.headers, secret_value=secret_value),
        "body": body,
    }


def capture_httpx_request(invoke_sdk_call: Any, transport: HttpCaptureTransport) -> dict[str, Any]:
    """Run an SDK call backed by HttpCaptureTransport and return the sanitized HTTP request."""
    try:
        invoke_sdk_call()
    except _RequestCaptured:
        pass
    except Exception:
        if not transport.requests:
            raise
    if not transport.requests:
        raise RuntimeError("No HTTP request was captured from the provider SDK.")
    return serialize_captured_request(transport.requests[-1])
