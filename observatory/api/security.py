"""Authentication, rate limits and cross-site request checks."""

import threading
import time
from collections import Counter
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ..limits import MAX_BODY_BYTES, MAX_TRACE_BYTES
from .dependencies import UsersDep

SESSION_COOKIE = "observatory_session"
bearer = HTTPBearer(auto_error=False, description="An API key")


class RateLimiter:
    """Counts requests per key in fixed time windows, within this process."""

    def __init__(self, limit, seconds):
        self.limit, self.seconds = limit, seconds
        self._lock = threading.Lock()
        self._window, self._counts = None, Counter()

    def allow(self, key):
        window = int(time.monotonic() // self.seconds)
        with self._lock:
            if window != self._window:
                self._window, self._counts = window, Counter()
            self._counts[key] += 1
            return self._counts[key] <= self.limit


def require_user(
    request: Request, users: UsersDep, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
):
    token = credentials.credentials if credentials else request.cookies.get(SESSION_COOKIE)
    user = users.authenticate(token) if token else None
    if not user:
        raise HTTPException(401, "Sign in or send a valid API key")
    if not request.app.state.request_limiter.allow(user["id"]):
        raise HTTPException(429, "Too many requests; slow down")
    return user


UserDep = Annotated[dict, Depends(require_user)]


def rejection(request):
    """Return (status, message) for a request to refuse before its body is read."""
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).netloc != request.headers.get("host"):
        return 403, "Cross-origin requests are disabled"
    if request.headers.get("sec-fetch-site") in {"cross-site", "same-site"} and request.url.path.startswith("/api/"):
        return 403, "Use the dashboard's own origin"
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdecimal():
            return 411, "Content-Length is required"
        limit = MAX_TRACE_BYTES if request.url.path.endswith("/application-traces") else MAX_BODY_BYTES
        if int(length) > limit:
            return 413, f"Request body exceeds {limit // 1024} KiB"
    return None
