"""Best-effort local instrumentation for an existing Python application."""

import json
import logging
import math
import queue
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from .application_traces import (
    CONTENT_FIELDS,
    MAX_SPANS,
    MAX_TRACE_BYTES,
    _text,
    validate_attempts,
    validate_candidates,
)

logger = logging.getLogger(__name__)


class ApplicationTracer:
    """Capture completed traces without sending application content by default."""

    def __init__(self, project, base_url="http://127.0.0.1:8000", capture_content=False, queue_size=128):
        _text(project, "project", 120)
        if not isinstance(capture_content, bool):
            raise ValueError("capture_content must be a boolean")
        if isinstance(queue_size, bool) or not isinstance(queue_size, int) or not 1 <= queue_size <= 10000:
            raise ValueError("queue_size must be between 1 and 10000")
        url = urlsplit(base_url)
        if (
            url.scheme != "http"
            or url.hostname not in ("127.0.0.1", "localhost")
            or url.username
            or url.password
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            raise ValueError("Application tracing supports only a local HTTP Observatory address")
        self.project = project
        self.base_url = base_url.rstrip("/")
        self.capture_content = capture_content
        self._queue = queue.Queue(maxsize=queue_size)
        self._condition = threading.Condition()
        self._pending = 0
        self._closed = False
        self._stop = threading.Event()
        self._token = None
        self._dropped = 0
        self._failed = 0
        self._opener = build_opener(ProxyHandler({}))
        self._worker = threading.Thread(target=self._send_loop, name="observatory-traces", daemon=True)
        self._worker.start()

    @contextmanager
    def trace(self, name):
        _text(name, "trace name", 120)
        trace = _ApplicationTrace(self, name)
        try:
            yield trace
        except BaseException:
            trace.status = "ERROR"
            raise
        finally:
            self._submit(trace.finish())

    def _submit(self, payload):
        encoded = json.dumps(payload, allow_nan=False).encode("utf-8")
        with self._condition:
            if self._closed or len(encoded) > MAX_TRACE_BYTES:
                self._dropped += 1
                logger.warning("Observatory trace dropped: tracer closed or trace exceeds size limit")
                return
            try:
                self._queue.put_nowait(encoded)
            except queue.Full:
                self._dropped += 1
                logger.warning("Observatory trace dropped: delivery queue is full")
                return
            self._pending += 1

    def _request(self, method, path, body=None):
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["X-Observatory-Token"] = self._token
        request = Request(self.base_url + path, data=body, headers=headers, method=method)
        with self._opener.open(request, timeout=5) as response:
            return json.load(response)

    def _send(self, payload):
        if not self._token:
            self._refresh_token()
        try:
            self._request("POST", "/api/v1/application-traces", payload)
        except HTTPError as exc:
            if exc.code != 403:
                raise
            exc.close()
            self._token = None
            self._refresh_token()
            self._request("POST", "/api/v1/application-traces", payload)

    def _refresh_token(self):
        session = self._request("GET", "/api/v1/session?token_only=1")
        if not isinstance(session, dict) or not isinstance(session.get("token"), str) or not session["token"]:
            raise ValueError("Invalid session response")
        self._token = session["token"]

    def _send_loop(self):
        while not self._stop.is_set() or not self._queue.empty():
            try:
                payload = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._send(payload)
            except (OSError, URLError, ValueError, KeyError) as exc:
                with self._condition:
                    self._failed += 1
                logger.warning("Observatory trace delivery failed (%s)", type(exc).__name__)
            finally:
                self._queue.task_done()
                with self._condition:
                    self._pending -= 1
                    self._condition.notify_all()

    def flush(self, timeout=5):
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    @property
    def delivery_stats(self):
        with self._condition:
            return {"pending": self._pending, "dropped": self._dropped, "failed": self._failed}

    def close(self, timeout=5):
        with self._condition:
            self._closed = True
        drained = self.flush(timeout)
        self._stop.set()
        return drained


class _ApplicationTrace:
    def __init__(self, tracer, name):
        self.tracer = tracer
        self.id = uuid.uuid4().hex
        self.name = name
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.origin = time.perf_counter()
        self.spans = []
        self.stack = []
        self.status = "OK"
        self.truncated = False
        self.content = {}
        self.attributes = {}
        self.retrieval_candidates = []
        self.model_attempts = []

    def record_candidates(self, candidates):
        """Record ranked chunks: dicts with chunk_id and optional score, source and text.

        Text and source are kept only when content capture is enabled.
        """
        items = [{"selected": True, **candidate, "rank": rank} for rank, candidate in enumerate(candidates, 1)]
        validate_candidates(items)
        if not self.tracer.capture_content:
            items = [{k: v for k, v in item.items() if k not in ("text", "source")} for item in items]
        self.retrieval_candidates = items

    def record_model_attempt(self, model, status="OK", **details):
        """Record one provider call; see ATTEMPT_FIELDS for the accepted details."""
        attempts = self.model_attempts + [
            {**details, "attempt": len(self.model_attempts) + 1, "model": model, "status": status}
        ]
        validate_attempts(attempts)
        self.model_attempts = attempts

    def record_content(self, field, value):
        if field not in CONTENT_FIELDS:
            raise ValueError("Invalid content field or value")
        if not self.tracer.capture_content:
            return
        if not isinstance(value, str) or len(value) > 20000:
            raise ValueError("Invalid content field or value")
        self.content[field] = value

    def record_attribute(self, key, value):
        if not isinstance(key, str) or not key.strip() or len(key) > 120:
            raise ValueError("attribute key must be a non-empty string of at most 120 characters")
        if not isinstance(value, (str, int, float, bool, type(None))) or isinstance(value, float) and value != value:
            raise ValueError("attribute value must be a primitive JSON value")
        self.attributes[key] = value

    @contextmanager
    def span(self, name):
        _text(name, "span name", 120)
        if len(self.spans) >= MAX_SPANS:
            if not self.truncated:
                logger.warning("Observatory trace truncated: span limit reached")
                self.truncated = True
            yield _IgnoredSpan()
            return
        started = time.perf_counter()
        item = {
            "id": uuid.uuid4().hex,
            "parent_id": self.stack[-1] if self.stack else None,
            "name": name,
            "start_ms": (started - self.origin) * 1000,
            "status": "OK",
        }
        self.spans.append(item)
        self.stack.append(item["id"])
        try:
            yield _ApplicationSpan(item, self.tracer.capture_content)
        except BaseException as exc:
            item["status"] = "ERROR"
            item["error_type"] = type(exc).__name__[:120]
            raise
        finally:
            item["duration_ms"] = (time.perf_counter() - started) * 1000
            self.stack.pop()

    def finish(self):
        payload = {
            "version": 1,
            "id": self.id,
            "project": self.tracer.project,
            "name": self.name,
            "started_at": self.started_at,
            "duration_ms": (time.perf_counter() - self.origin) * 1000,
            "status": self.status,
            "truncated": self.truncated,
            "spans": self.spans,
        }
        if self.attributes:
            payload["attributes"] = self.attributes
        if self.content:
            payload["content"] = self.content
        if self.retrieval_candidates:
            payload["retrieval_candidates"] = self.retrieval_candidates
        if self.model_attempts:
            payload["model_attempts"] = self.model_attempts
        for field in (
            "session_id",
            "correlation_id",
            "parent_request_id",
            "source",
            "environment",
            "provider_request_id",
        ):
            if field in self.attributes:
                payload[field] = self.attributes[field]
        return payload


class _ApplicationSpan:
    def __init__(self, item, capture_content):
        self.item = item
        self.capture_content = capture_content

    def record_count(self, count):
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 1000000:
            raise ValueError("count must be a nonnegative integer")
        self.item["count"] = count

    def record_attribute(self, key, value):
        if not isinstance(key, str) or not key.strip() or len(key) > 120:
            raise ValueError("attribute key must be a non-empty string of at most 120 characters")
        if not isinstance(value, (str, int, float, bool, type(None))) or isinstance(value, float) and value != value:
            raise ValueError("attribute value must be a primitive JSON value")
        self.item.setdefault("attributes", {})[key] = value

    def record_metric(self, key, value):
        if not isinstance(key, str) or not key.strip() or len(key) > 120:
            raise ValueError("metric key must be a non-empty string of at most 120 characters")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("metric value must be a finite nonnegative number")
        self.item.setdefault("metrics", {})[key] = value

    def record_content(self, field, value):
        if field not in CONTENT_FIELDS:
            raise ValueError("Invalid content field or value")
        if not self.capture_content:
            return
        if not isinstance(value, str) or len(value) > 20000:
            raise ValueError("Invalid content field or value")
        self.item.setdefault("content", {})[field] = value


class _IgnoredSpan:
    def record_count(self, count):
        pass

    def record_content(self, field, value):
        pass

    def record_attribute(self, key, value):
        pass

    def record_metric(self, key, value):
        pass
