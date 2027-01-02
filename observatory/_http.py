"""Standard-library HTTP helpers shared by the SDK client and tracer."""

import os
from urllib.request import ProxyHandler, build_opener


def no_proxy_opener():
    return build_opener(ProxyHandler({}))


def authorization(api_key=None):
    key = api_key or os.environ.get("OBSERVATORY_API_KEY")
    if not key:
        raise ValueError("Pass api_key or set OBSERVATORY_API_KEY; create a key in the dashboard")
    return {"Authorization": f"Bearer {key}"}
