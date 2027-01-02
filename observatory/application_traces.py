"""Validation for independently captured application traces."""

import math
import re
from datetime import datetime

from .limits import MAX_ATTEMPTS, MAX_CANDIDATES, MAX_CONTENT_CHARS, MAX_SPANS, MAX_TRACE_BYTES

__all__ = [
    "ATTEMPT_FIELDS",
    "CANDIDATE_FIELDS",
    "CONTENT_FIELDS",
    "MAX_ATTEMPTS",
    "MAX_CANDIDATES",
    "MAX_CONTENT_CHARS",
    "MAX_SPANS",
    "MAX_TRACE_BYTES",
    "validate_application_trace",
    "validate_attempts",
    "validate_attribute_entry",
    "validate_attributes_map",
    "validate_candidates",
    "validate_content_entry",
    "validate_content_map",
    "validate_count",
    "validate_metric_entry",
    "validate_metrics_map",
    "validate_nonnegative_number",
    "validate_text",
]

CONTENT_FIELDS = {"question", "context", "prompt", "answer", "raw_input", "raw_output", "reference"}
CANDIDATE_FIELDS = {"rank", "chunk_id", "source", "score", "text", "selected"}
ATTEMPT_FIELDS = {
    "attempt",
    "provider",
    "model",
    "status",
    "latency_ms",
    "ttft_ms",
    "input_tokens",
    "output_tokens",
    "finish_reason",
    "provider_request_id",
}
SPAN_FIELDS = {
    "id",
    "parent_id",
    "name",
    "start_ms",
    "duration_ms",
    "status",
    "error_type",
    "count",
    "content",
    "attributes",
    "metrics",
}
IDENTIFIER = re.compile(r"^[0-9a-f]{32}$")


def validate_text(value, label, maximum):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{label} must be a non-empty string of at most {maximum} characters")


def validate_nonnegative_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a finite nonnegative number")


def validate_count(count):
    if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 1_000_000:
        raise ValueError("count must be a nonnegative integer")


def validate_content_entry(field, value, check_value=True):
    if field not in CONTENT_FIELDS:
        raise ValueError("Invalid content field or value")
    if check_value and (not isinstance(value, str) or len(value) > MAX_CONTENT_CHARS):
        raise ValueError(f"Content values must be strings of at most {MAX_CONTENT_CHARS} characters")


def validate_content_map(content):
    if not isinstance(content, dict) or not set(content).issubset(CONTENT_FIELDS):
        raise ValueError("Invalid content fields")
    for field, value in content.items():
        validate_content_entry(field, value)


def validate_attribute_entry(key, value):
    if not isinstance(key, str) or not key.strip() or len(key) > 120:
        raise ValueError("attribute key must be a non-empty string of at most 120 characters")
    if not isinstance(value, (str, int, float, bool, type(None))) or (
        isinstance(value, float) and not math.isfinite(value)
    ):
        raise ValueError("attribute value must be a finite primitive JSON value")


def validate_attributes_map(attributes, label="attributes"):
    if not isinstance(attributes, dict):
        raise ValueError(f"{label} must be a JSON object with primitive values")
    for key, value in attributes.items():
        validate_attribute_entry(key, value)


def validate_metric_entry(key, value):
    if not isinstance(key, str) or not key.strip() or len(key) > 120:
        raise ValueError("metric key must be a non-empty string of at most 120 characters")
    validate_nonnegative_number(value, "metric value")


def validate_metrics_map(metrics):
    if not isinstance(metrics, dict):
        raise ValueError("span metrics must be finite nonnegative numbers")
    for key, value in metrics.items():
        validate_metric_entry(key, value)


def validate_candidates(items):
    if not isinstance(items, list) or len(items) > MAX_CANDIDATES:
        raise ValueError(f"retrieval_candidates must be a list of at most {MAX_CANDIDATES} items")
    for item in items:
        if not isinstance(item, dict) or set(item) - CANDIDATE_FIELDS or not {"rank", "chunk_id"}.issubset(item):
            raise ValueError("Invalid retrieval candidate fields")
        if type(item["rank"]) is not int or item["rank"] < 1:
            raise ValueError("candidate rank must be a positive integer")
        validate_text(item["chunk_id"], "candidate chunk_id", 512)
        if item.get("source") is not None:
            validate_text(item["source"], "candidate source", 512)
        score = item.get("score")
        if score is not None and (
            isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)
        ):
            raise ValueError("candidate score must be a finite number")
        if "text" in item and (not isinstance(item["text"], str) or len(item["text"]) > MAX_CONTENT_CHARS):
            raise ValueError(f"candidate text must be a string of at most {MAX_CONTENT_CHARS} characters")
        if "selected" in item and not isinstance(item["selected"], bool):
            raise ValueError("candidate selected must be a boolean")


def validate_attempts(items):
    if not isinstance(items, list) or len(items) > MAX_ATTEMPTS:
        raise ValueError(f"model_attempts must be a list of at most {MAX_ATTEMPTS} items")
    for item in items:
        if (
            not isinstance(item, dict)
            or set(item) - ATTEMPT_FIELDS
            or not {"attempt", "model", "status"}.issubset(item)
        ):
            raise ValueError("Invalid model attempt fields")
        if type(item["attempt"]) is not int or item["attempt"] < 1:
            raise ValueError("attempt must be a positive integer")
        if item["status"] not in ("OK", "ERROR"):
            raise ValueError("Invalid model attempt status")
        for key in ("model", "provider", "finish_reason", "provider_request_id"):
            if item.get(key) is not None:
                validate_text(item[key], key, 256)
        for key in ("latency_ms", "ttft_ms"):
            if item.get(key) is not None:
                validate_nonnegative_number(item[key], f"attempt {key}")
        for key in ("input_tokens", "output_tokens"):
            if item.get(key) is not None and (type(item[key]) is not int or item[key] < 0):
                raise ValueError(f"{key} must be a nonnegative integer")


def validate_application_trace(data):
    required = {"version", "id", "project", "name", "started_at", "duration_ms", "status", "truncated", "spans"}
    optional = {
        "session_id",
        "correlation_id",
        "parent_request_id",
        "source",
        "environment",
        "provider_request_id",
        "content",
        "attributes",
        "retrieval_candidates",
        "model_attempts",
    }
    if not isinstance(data, dict) or not required.issubset(data) or set(data) - required - optional:
        raise ValueError("Invalid application trace fields")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("Unsupported application trace version")
    if not isinstance(data["id"], str) or not IDENTIFIER.fullmatch(data["id"]):
        raise ValueError("Invalid trace ID")
    validate_text(data["project"], "project", 120)
    validate_text(data["name"], "trace name", 120)
    validate_text(data["started_at"], "started_at", 64)
    try:
        timestamp = datetime.fromisoformat(data["started_at"])
    except ValueError as exc:
        raise ValueError("started_at must be an ISO timestamp") from exc
    if timestamp.utcoffset() is None:
        raise ValueError("started_at must include a timezone")
    validate_nonnegative_number(data["duration_ms"], "trace duration")
    if data["status"] not in ("OK", "ERROR"):
        raise ValueError("Invalid trace status")
    if not isinstance(data["truncated"], bool):
        raise ValueError("truncated must be a boolean")
    for key in optional & set(data):
        if key in {"content", "attributes", "retrieval_candidates", "model_attempts"}:
            continue
        validate_text(data[key], key, 256)
    validate_candidates(data.get("retrieval_candidates", []))
    validate_attempts(data.get("model_attempts", []))
    if "content" in data:
        validate_content_map(data["content"])
    if "attributes" in data:
        validate_attributes_map(data["attributes"])
    if not isinstance(data["spans"], list) or len(data["spans"]) > MAX_SPANS:
        raise ValueError(f"Trace must contain at most {MAX_SPANS} spans")
    seen = set()
    for span in data["spans"]:
        if not isinstance(span, dict) or set(span) - SPAN_FIELDS:
            raise ValueError("Invalid span fields")
        if not {"id", "parent_id", "name", "start_ms", "duration_ms", "status"}.issubset(span):
            raise ValueError("Missing span fields")
        if not isinstance(span["id"], str) or not IDENTIFIER.fullmatch(span["id"]) or span["id"] in seen:
            raise ValueError("Invalid or duplicate span ID")
        if span["parent_id"] is not None and span["parent_id"] not in seen:
            raise ValueError("Span parent must precede its child")
        seen.add(span["id"])
        validate_text(span["name"], "span name", 120)
        validate_nonnegative_number(span["start_ms"], "span start")
        validate_nonnegative_number(span["duration_ms"], "span duration")
        if span["status"] not in ("OK", "ERROR"):
            raise ValueError("Invalid span status")
        if "error_type" in span:
            validate_text(span["error_type"], "error type", 120)
        if "count" in span:
            validate_count(span["count"])
        if "attributes" in span:
            validate_attributes_map(span["attributes"], "span attributes")
        if "metrics" in span:
            validate_metrics_map(span["metrics"])
        if "content" in span:
            validate_content_map(span["content"])
    return data
