"""FastAPI application: versioned API, dashboard files and the background worker."""

import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from ..errors import ConflictError, NotFoundError, QueueFullError, UnavailableError
from ..services.datasets import seed_benchmarks
from ..storage.documents import LOCAL_DSN, DocumentStore
from ..worker.jobs import Jobs
from .document_routes import router as document_router
from .routes import router
from .security import rejection

STATIC = Path(__file__).resolve().parents[1] / "static"
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; "
    "connect-src 'self'; object-src 'none'; frame-ancestors 'none'"
)


def error_response(status, message, details=None):
    body = {"error": message}
    if details:
        body["details"] = details
    return JSONResponse(body, status)


def _describe(error):
    field = ".".join(str(part) for part in error["loc"][1:]) or "body"
    if error["type"] == "missing":
        message = f"{field} is required"
    elif error["type"] == "model_attributes_type":
        message = f"{field} must be an object"
    elif error["msg"].startswith("Input should "):
        message = f"{field} must {error['msg'].removeprefix('Input should ')}"
    else:
        message = f"{field}: {error['msg']}"
    return {"field": field, "message": message}


def add_error_handlers(app):
    @app.exception_handler(RequestValidationError)
    def invalid_request(request, exc):
        details = [_describe(error) for error in exc.errors()]
        return error_response(400, "; ".join(d["message"] for d in details[:3]), details)

    @app.exception_handler(HTTPException)
    def http_error(request, exc):
        return error_response(exc.status_code, exc.detail)

    @app.exception_handler(Exception)
    def unexpected_error(request, exc):
        # The server log has the traceback; messages may contain request data.
        return error_response(500, "Internal server error")

    for kind, status in (
        (ValueError, 400),
        (NotFoundError, 404),
        (ConflictError, 409),
        (QueueFullError, 429),
        (UnavailableError, 503),
    ):
        app.add_exception_handler(kind, lambda request, exc, status=status: error_response(status, str(exc)))


def add_request_guard(app):
    @app.middleware("http")
    async def guard(request, call_next):
        refused = rejection(request)
        if refused and refused[0] == 413:
            # Closing with unread data resets the connection before the client sees the error.
            async for _ in request.stream():
                pass
        response = error_response(*refused) if refused else await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        path = request.url.path
        if path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        elif not path.startswith("/docs"):
            response.headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
        return response


def create_app(store, start_worker=True, documents=None):
    documents = documents or DocumentStore(os.environ.get("DATABASE_URL", LOCAL_DSN), store.path.parent / "documents")
    jobs = Jobs(store, documents)

    @asynccontextmanager
    async def lifespan(app):
        seed_benchmarks(store)
        if start_worker:
            jobs.start()
        yield
        jobs.close()

    app = FastAPI(
        title="RAG Observatory",
        version="1",
        description="Send the `token` from `/api/v1/session` as `X-Observatory-Token` on write requests.",
        lifespan=lifespan,
        redoc_url=None,
    )
    app.state.store, app.state.documents, app.state.jobs = store, documents, jobs
    app.state.token = secrets.token_urlsafe(32)
    add_error_handlers(app)
    add_request_guard(app)
    app.include_router(router, prefix="/api/v1")
    app.include_router(document_router, prefix="/api/v1")
    app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app


def serve(store, port=8000):
    uvicorn.run(create_app(store), host=os.environ.get("OBSERVATORY_BIND_HOST", "127.0.0.1"), port=port)
