"""Application objects shared by every router."""

from typing import Annotated

from fastapi import Depends, Request

from ..storage.results import Store
from ..storage.users import Users


def get_store(request: Request) -> Store:
    return request.app.state.store


def get_users(request: Request) -> Users:
    return request.app.state.users


StoreDep = Annotated[Store, Depends(get_store)]
UsersDep = Annotated[Users, Depends(get_users)]
