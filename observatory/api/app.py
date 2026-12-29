"""FastAPI application: versioned API and dashboard files."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from ..errors import ConflictError, NotFoundError, QueueFullError, UnavailableError
from ..limits import REQUESTS_PER_MINUTE, SIGN_IN_ATTEMPTS_PER_5_MINUTES
from ..services.datasets import seed_benchmarks
from ..storage.documents import DocumentStore
from ..storage.results import Store
from ..storage.users import Users
from .account_routes import public
from .account_routes import router as account_router
from .document_routes import router as document_router
from .routes import router
from .security import RateLimiter, rejection, require_user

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
    def invalid_request(_, exc):
        details = [_describe(error) for error in exc.errors()]
        return error_response(400, "; ".join(d["message"] for d in details[:3]), details)

    @app.exception_handler(HTTPException)
    def http_error(_, exc):
        return error_response(exc.status_code, exc.detail)

    @app.exception_handler(Exception)
    def unexpected_error(*args):
        del args
        # The server log has the traceback; messages may contain request data.
        return error_response(500, "Internal server error")

    for kind, status in (
        (ValueError, 400),
        (NotFoundError, 404),
        (ConflictError, 409),
        (QueueFullError, 429),
        (UnavailableError, 503),
    ):
        app.add_exception_handler(kind, lambda _, exc, status=status: error_response(status, str(exc)))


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


def create_app(database, files):
    store = Store(database)

    @asynccontextmanager
    async def lifespan(_):
        seed_benchmarks(store)
        store.add_missing_signals()
        yield

    app = FastAPI(
        title="RAG Observatory",
        version="1",
        description="Sign in on the dashboard to try requests here, or send an API key as a bearer token.",
        lifespan=lifespan,
        redoc_url=None,
    )
    app.state.store, app.state.documents, app.state.users = store, DocumentStore(database, files), Users(database)
    app.state.sign_in_limiter = RateLimiter(SIGN_IN_ATTEMPTS_PER_5_MINUTES, 300)
    app.state.sign_up_limiter = RateLimiter(SIGN_IN_ATTEMPTS_PER_5_MINUTES, 300)
    app.state.request_limiter = RateLimiter(REQUESTS_PER_MINUTE, 60)
    add_error_handlers(app)
    add_request_guard(app)
    app.include_router(public, prefix="/api/v1")
    for protected in (router, document_router, account_router):
        app.include_router(protected, prefix="/api/v1", dependencies=[Depends(require_user)])
    app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app


def serve(database, files, port=8000):
    uvicorn.run(create_app(database, files), host=os.environ.get("OBSERVATORY_BIND_HOST", "127.0.0.1"), port=port)
