"""Sign-in, API keys and the health check."""

from fastapi import APIRouter, HTTPException, Request, Response

from . import schemas
from .dependencies import StoreDep, UsersDep
from .security import SESSION_COOKIE, UserDep

public = APIRouter(tags=["account"])
router = APIRouter(tags=["account"])


@public.get("/health")
def health(store: StoreDep) -> dict[str, str]:
    """Succeeds only when the database answers."""
    with store.connect() as db:
        db.execute("SELECT 1")
    return {"status": "ok"}


@public.post("/accounts", status_code=201)
def sign_up(body: schemas.SignInRequest, request: Request, users: UsersDep) -> None:
    """Create a new non-admin account."""
    client = request.client.host if request.client else ""
    if not request.app.state.sign_up_limiter.allow(client):
        raise HTTPException(429, "Too many sign-up attempts; wait a few minutes")
    users.create(body.email, body.password)


@public.post("/session", status_code=204)
def sign_in(body: schemas.SignInRequest, request: Request, response: Response, users: UsersDep) -> None:
    """Start a browser session. Programs should send an API key instead."""
    client = request.client.host if request.client else ""
    if not request.app.state.sign_in_limiter.allow((client, body.email.strip().lower())):
        raise HTTPException(429, "Too many sign-in attempts; wait a few minutes")
    token = users.sign_in(body.email, body.password)
    if not token:
        raise HTTPException(401, "Wrong email or password")
    secure = request.url.scheme == "https"
    response.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="strict", secure=secure)


@router.delete("/session", status_code=204)
def sign_out(request: Request, response: Response, users: UsersDep) -> None:
    users.sign_out(request.cookies.get(SESSION_COOKIE, ""))
    response.delete_cookie(SESSION_COOKIE)


@router.get("/api-keys")
def list_api_keys(user: UserDep, users: UsersDep) -> list[schemas.ApiKey]:
    return users.keys(user["id"])


@router.post("/api-keys", status_code=201)
def create_api_key(body: schemas.ApiKeyRequest, user: UserDep, users: UsersDep) -> schemas.NewApiKey:
    """The key is shown only in this response."""
    return users.create_key(user["id"], body.name)


@router.delete("/api-keys/{key_id}", status_code=204)
def delete_api_key(key_id: str, user: UserDep, users: UsersDep) -> None:
    users.delete_key(user["id"], key_id)
