"""Application objects shared by every router."""

from typing import Annotated

from fastapi import Depends, Request

from ..storage.sqlite import Store
from ..worker.jobs import Jobs


def get_store(request: Request) -> Store:
    return request.app.state.store


def get_jobs(request: Request) -> Jobs:
    return request.app.state.jobs


StoreDep = Annotated[Store, Depends(get_store)]
JobsDep = Annotated[Jobs, Depends(get_jobs)]
