"""Loopback HTTP API and dashboard with a bounded asynchronous job worker."""

import hmac
import importlib.util
import json
import os
import re
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..application_traces import MAX_TRACE_BYTES
from ..evaluation.experiment import compare, drift_report
from ..llm.providers import capabilities
from ..rag.documents import FORMATS
from ..services.datasets import dataset_questions, import_uploads, register_dataset, seed_benchmarks
from ..worker.jobs import Jobs

STATIC = Path(__file__).resolve().parents[1] / "static"
STATIC_FILES = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; "
    "connect-src 'self'; object-src 'none'; frame-ancestors 'none'"
)
MAX_BODY = 30 * 1024 * 1024
MAX_OFFSET = 10000000
OPTIONAL_MODULES = ("mlflow", "ragas", "openai", "pypdf", "docx", "pptx", "openpyxl")
LIMITS = {
    "file_mib": 10,
    "total_upload_mib": 20,
    "chunks": 10000,
    "cases_per_job": 500,
    "pending_jobs": 8,
    "workers": 1,
}
ERROR_STATUSES = ((PermissionError, 403), (KeyError, 404), (OverflowError, 429), ((ValueError, TypeError), 400))


def session_details(token):
    return {
        "token": token,
        "formats": sorted(FORMATS),
        "limits": LIMITS,
        "capabilities": {
            **capabilities(),
            "openai_key_configured": bool(os.environ.get("OPENAI_API_KEY")),
            **{module: importlib.util.find_spec(module) is not None for module in OPTIONAL_MODULES},
        },
    }


class Query:
    """Typed access to URL query parameters."""

    def __init__(self, raw):
        self.values = parse_qs(raw)

    def text(self, key, default=None):
        if key not in self.values and default is None:
            raise KeyError(key)
        return self.values.get(key, [default])[0]

    def number(self, key, default, maximum):
        value = int(self.text(key, default))
        if not 0 <= value <= maximum:
            raise ValueError(f"Invalid {key}")
        return value

    def page(self):
        return self.number("limit", 100, 200), self.number("offset", 0, MAX_OFFSET)


def found(value, label):
    return (value, 200) if value else ({"error": f"{label} not found"}, 404)


class Api:
    """Maps routes to use cases. Every endpoint returns (body, status)."""

    def __init__(self, store, jobs, token):
        self.store, self.token = store, token
        get_routes = {
            r"/api/session": self.session,
            r"/api/runs": lambda q: (store.runs(*q.page()), 200),
            r"/api/traces": lambda q: (store.traces(q.text("run", ""), *q.page()), 200),
            r"/api/trace/([^/]*)": lambda q, i: found(store.trace(i), "Trace"),
            r"/api/application-traces": lambda q: (store.application_traces(*q.page()), 200),
            r"/api/application-traces/([^/]*)": lambda q, i: found(store.application_trace(i), "Application trace"),
            r"/api/datasets": lambda q: (store.benchmarks(), 200),
            r"/api/datasets/([^/]*)": lambda q, i: (store.benchmark(i), 200),
            r"/api/datasets/([^/]*)/questions": self.questions,
            r"/api/jobs": lambda q: (store.jobs(), 200),
            r"/api/jobs/([^/]*)": lambda q, i: (store.job(i), 200),
            r"/api/compare": lambda q: (compare(store, q.text("baseline"), q.text("candidate")), 200),
            r"/api/drift": lambda q: (drift_report(), 200),
        }
        self.get_routes = [(re.compile(pattern), endpoint) for pattern, endpoint in get_routes.items()]
        self.post_routes = {
            "/api/datasets": lambda data: (register_dataset(store, data), 201),
            "/api/uploads": lambda data: (import_uploads(store, data), 201),
            "/api/experiments": lambda data: (jobs.submit_experiment(data), 202),
            "/api/evaluations": lambda data: (jobs.submit_external(data), 202),
            "/api/predictions": lambda data: (jobs.submit_predictions(data), 202),
            "/api/application-traces": self.save_application_trace,
        }

    def session(self, query):
        if query.text("token_only", "") == "1":
            return {"token": self.token}, 200
        return session_details(self.token), 200

    def questions(self, query, identifier):
        return dataset_questions(self.store, identifier, query.text("split", "test")), 200

    def save_application_trace(self, data):
        self.store.save_application_trace(data)
        return {"id": data["id"]}, 201

    def get(self, path, query):
        for pattern, endpoint in self.get_routes:
            match = pattern.fullmatch(path)
            if match:
                return endpoint(query, *match.groups())
        return {"error": "Not found"}, 404

    def post(self, path, data):
        endpoint = self.post_routes.get(path)
        return endpoint(data) if endpoint else ({"error": "Not found"}, 404)


def error_status(exc):
    return next((status for kind, status in ERROR_STATUSES if isinstance(exc, kind)), None)


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def make_handler(api):
    class Handler(BaseHTTPRequestHandler):
        def check_local_request(self):
            port = self.server.server_port
            allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if self.headers.get("Host", "") not in allowed:
                raise PermissionError("Invalid Host header; access the loopback address")
            origin = self.headers.get("Origin")
            if origin and origin not in {f"http://{host}" for host in allowed}:
                raise PermissionError("Cross-origin requests are disabled")
            if self.headers.get("Sec-Fetch-Site") in {"cross-site", "same-site"}:
                raise PermissionError("Use the dashboard's own origin")

        def read_json(self, path):
            if not hmac.compare_digest(self.headers.get("X-Observatory-Token", ""), api.token):
                raise PermissionError("Missing local session token; refresh the dashboard or initialize the SDK")
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Use Content-Type: application/json")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise OverflowError("Request body must be between 1 byte and 30 MiB")
            if path == "/api/application-traces" and length > MAX_TRACE_BYTES:
                raise ValueError("Application trace exceeds 256 KiB")
            data = json.loads(self.rfile.read(length), parse_constant=_reject_constant)
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self):
            try:
                self.check_local_request()
                url = urlparse(self.path)
                if url.path in STATIC_FILES:
                    self.send_static(*STATIC_FILES[url.path])
                else:
                    self.respond(*api.get(url.path, Query(url.query)))
            except Exception as exc:
                status = error_status(exc)
                if status is None:
                    raise
                self.respond({"error": str(exc)}, status)

        def do_POST(self):
            try:
                self.check_local_request()
                path = urlparse(self.path).path
                self.respond(*api.post(path, self.read_json(path)))
            except Exception as exc:
                status = error_status(exc)
                # Unexpected errors (for example from document parsers) expose their type only.
                message = str(exc) if status else f"{type(exc).__name__}: file or request could not be processed"
                self.respond({"error": message}, status or 400)

        def send_static(self, name, mime):
            headers = {"Content-Security-Policy": CONTENT_SECURITY_POLICY}
            self.send_body((STATIC / name).read_bytes(), mime, 200, headers)

        def respond(self, data, status=200):
            payload = json.dumps(data, allow_nan=False).encode()
            self.send_body(payload, "application/json", status, {"Cache-Control": "no-store"})

        def send_body(self, payload, mime, status, headers):
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def create_server(store, port=8000, start_worker=True):
    seed_benchmarks(store)
    jobs = Jobs(store)
    api = Api(store, jobs, secrets.token_urlsafe(32))
    host = os.environ.get("OBSERVATORY_BIND_HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), make_handler(api))
    server.daemon_threads = True
    server.jobs = jobs
    if start_worker:
        jobs.start()
    return server


def serve(store, port=8000):
    server = create_server(store, port)
    print(f"RAG Observatory: http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.jobs.close()
        server.server_close()
