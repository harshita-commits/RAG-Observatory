"""Loopback-only request checks and the local session token."""

import hmac
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader

from ..application_traces import MAX_TRACE_BYTES

LOCAL_HOSTS = {"127.0.0.1", "localhost"}
MAX_BODY_BYTES = 30 * 1024 * 1024

token_header = APIKeyHeader(name="X-Observatory-Token", auto_error=False)


def require_token(request: Request, token: Annotated[str | None, Depends(token_header)]):
    if not hmac.compare_digest((token or "").encode(), request.app.state.token.encode()):
        raise HTTPException(403, "Missing local session token; refresh the dashboard or initialize the SDK")


def rejection(request):
    """Return (status, message) for a request to refuse before its body is read."""
    if request.url.hostname not in LOCAL_HOSTS:
        return 403, "Invalid Host header; access the loopback address"
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{request.headers['host']}":
        return 403, "Cross-origin requests are disabled"
    if request.headers.get("sec-fetch-site") in {"cross-site", "same-site"}:
        return 403, "Use the dashboard's own origin"
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdecimal():
            return 411, "Content-Length is required"
        limit = MAX_TRACE_BYTES if request.url.path.endswith("/application-traces") else MAX_BODY_BYTES
        if int(length) > limit:
            return 413, f"Request body exceeds {limit // 1024} KiB"
    return None
