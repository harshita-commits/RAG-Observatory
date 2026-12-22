"""Validation for independently captured application traces."""
import math
import re
from datetime import datetime

MAX_TRACE_BYTES = 256 * 1024
MAX_SPANS = 100
CONTENT_FIELDS = {"question", "context", "prompt", "answer"}
IDENTIFIER = re.compile(r"^[0-9a-f]{32}$")


def _text(value, label, maximum):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{label} must be a non-empty string of at most {maximum} characters")


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a finite nonnegative number")


def validate_application_trace(data):
    if not isinstance(data, dict) or set(data) != {"version", "id", "project", "name", "started_at", "duration_ms", "status", "truncated", "spans"}:
        raise ValueError("Invalid application trace fields")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("Unsupported application trace version")
    if not isinstance(data["id"], str) or not IDENTIFIER.fullmatch(data["id"]):
        raise ValueError("Invalid trace ID")
    _text(data["project"], "project", 120)
    _text(data["name"], "trace name", 120)
    _text(data["started_at"], "started_at", 64)
    try:
        timestamp = datetime.fromisoformat(data["started_at"])
    except ValueError as exc:
        raise ValueError("started_at must be an ISO timestamp") from exc
    if timestamp.utcoffset() is None:
        raise ValueError("started_at must include a timezone")
    _number(data["duration_ms"], "trace duration")
    if data["status"] not in ("OK", "ERROR"):
        raise ValueError("Invalid trace status")
    if not isinstance(data["truncated"], bool):
        raise ValueError("truncated must be a boolean")
    if not isinstance(data["spans"], list) or len(data["spans"]) > MAX_SPANS:
        raise ValueError(f"Trace must contain at most {MAX_SPANS} spans")
    seen = set()
    for span in data["spans"]:
        if not isinstance(span, dict) or set(span) - {"id", "parent_id", "name", "start_ms", "duration_ms", "status", "error_type", "count", "content"}:
            raise ValueError("Invalid span fields")
        if not {"id", "parent_id", "name", "start_ms", "duration_ms", "status"}.issubset(span):
            raise ValueError("Missing span fields")
        if not isinstance(span["id"], str) or not IDENTIFIER.fullmatch(span["id"]) or span["id"] in seen:
            raise ValueError("Invalid or duplicate span ID")
        if span["parent_id"] is not None and span["parent_id"] not in seen:
            raise ValueError("Span parent must precede its child")
        seen.add(span["id"])
        _text(span["name"], "span name", 120)
        _number(span["start_ms"], "span start")
        _number(span["duration_ms"], "span duration")
        if span["status"] not in ("OK", "ERROR"):
            raise ValueError("Invalid span status")
        if "error_type" in span:
            _text(span["error_type"], "error type", 120)
        if "count" in span and (isinstance(span["count"], bool) or not isinstance(span["count"], int) or not 0 <= span["count"] <= 1000000):
            raise ValueError("count must be a nonnegative integer")
        if "content" in span:
            content = span["content"]
            if not isinstance(content, dict) or not set(content).issubset(CONTENT_FIELDS):
                raise ValueError("Invalid content fields")
            for value in content.values():
                if not isinstance(value, str) or len(value) > 20000:
                    raise ValueError("Content values must be strings of at most 20000 characters")
    return data
