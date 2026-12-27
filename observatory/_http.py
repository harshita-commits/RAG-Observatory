"""Shared standard-library HTTP helpers for loopback Observatory clients."""

import json
from urllib.request import ProxyHandler, Request, build_opener


def no_proxy_opener():
    return build_opener(ProxyHandler({}))


def fetch_session_token(opener, base_url, timeout=5):
    request = Request(f"{base_url}/api/v1/session?token_only=1", headers={"Content-Type": "application/json"})
    with opener.open(request, timeout=timeout) as response:
        session = json.load(response)
    if not isinstance(session, dict) or not isinstance(session.get("token"), str) or not session["token"]:
        raise ValueError("Invalid session response")
    return session["token"]
