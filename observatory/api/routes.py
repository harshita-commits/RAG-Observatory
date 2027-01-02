"""API endpoints. Handlers are synchronous, so FastAPI runs them in its thread pool."""

import importlib.util
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query

from ..errors import NotFoundError
from ..evaluation.experiment import compare, drift_report
from ..limits import LIMITS
from ..llm.providers import capabilities
from ..rag.documents import FORMATS
from ..services.datasets import dataset_questions, import_uploads, register_dataset
from ..services.submissions import prepare_experiment, prepare_external, prepare_predictions
from . import schemas
from .dependencies import StoreDep
from .security import UserDep

OPTIONAL_MODULES = ("mlflow", "ragas")

router = APIRouter(responses={"4XX": {"model": schemas.ErrorResponse}})

Limit = Annotated[int, Query(ge=0, le=200)]
Offset = Annotated[int, Query(ge=0, le=10_000_000)]


def found(value, label):
    if value is None:
        raise NotFoundError(f"{label} not found")
    return value


@router.get("/session", tags=["session"])
def session(user: UserDep) -> dict[str, Any]:
    """The signed-in user, plus parser/provider capabilities and limits."""
    return {
        "email": user["email"],
        "admin": user["admin"],
        "formats": sorted(FORMATS),
        "limits": LIMITS,
        "capabilities": {
            **capabilities(),
            **{module: importlib.util.find_spec(module) is not None for module in OPTIONAL_MODULES},
        },
    }


@router.get("/datasets", tags=["datasets"])
def list_datasets(store: StoreDep) -> list[schemas.DatasetSummary]:
    return store.benchmarks()


@router.get("/datasets/{dataset_id}", tags=["datasets"])
def get_dataset(dataset_id: str, store: StoreDep) -> dict[str, Any]:
    return store.benchmark(dataset_id)


@router.get("/datasets/{dataset_id}/questions", tags=["datasets"])
def get_dataset_questions(dataset_id: str, store: StoreDep, split: schemas.Split = "test") -> schemas.DatasetQuestions:
    """Case IDs and questions only, without references or evidence labels."""
    return dataset_questions(store, dataset_id, split)


@router.post("/datasets", status_code=201, tags=["datasets"])
def create_dataset(body: schemas.DatasetRequest, store: StoreDep) -> schemas.Identifier:
    """Register an immutable benchmark; its ID is derived from its content."""
    return register_dataset(store, body.payload())


@router.post("/uploads", status_code=201, tags=["datasets"])
def upload_documents(body: schemas.UploadRequest, store: StoreDep) -> schemas.UploadResponse:
    """Extract and chunk files into an unlabeled benchmark."""
    return import_uploads(store, body.payload())


@router.post("/experiments", status_code=202, tags=["jobs"])
def submit_experiment(body: schemas.ExperimentRequest, store: StoreDep) -> schemas.Job:
    """Queue a built-in RAG experiment on a registered benchmark."""
    return store.enqueue(prepare_experiment(store, body.payload()))


@router.post("/evaluations", status_code=202, tags=["jobs"])
def submit_evaluation(body: schemas.EvaluationRequest, store: StoreDep) -> schemas.Job:
    """Queue evaluation of outputs from an existing pipeline."""
    return store.enqueue(prepare_external(body.payload()))


@router.post("/predictions", status_code=202, tags=["jobs"])
def submit_predictions(body: schemas.PredictionRequest, store: StoreDep) -> schemas.Job:
    """Join predictions to a saved benchmark's labels and queue their evaluation."""
    return store.enqueue(prepare_predictions(store, body.payload()))


@router.get("/jobs", tags=["jobs"])
def list_jobs(store: StoreDep) -> list[schemas.Job]:
    return store.jobs()


@router.get("/jobs/{job_id}", tags=["jobs"])
def get_job(job_id: str, store: StoreDep) -> schemas.Job:
    return store.job(job_id)


@router.post("/jobs/{job_id}/cancel", tags=["jobs"])
def cancel_job(job_id: str, store: StoreDep) -> schemas.Job:
    """A running job stops after its current page or question."""
    return store.cancel_job(job_id)


@router.post("/jobs/{job_id}/retry", tags=["jobs"])
def retry_job(job_id: str, store: StoreDep) -> schemas.Job:
    """Run a failed or cancelled job again from the start."""
    return store.retry_job(job_id)


@router.get("/runs", tags=["results"])
def list_runs(store: StoreDep, limit: Limit = 100, offset: Offset = 0) -> list[dict[str, Any]]:
    return store.runs(limit, offset)


@router.get("/runs/{run_id}", tags=["results"])
def get_run(run_id: str, store: StoreDep) -> dict[str, Any]:
    return store.run(run_id)


@router.get("/traces", tags=["results"])
def list_traces(store: StoreDep, run: str = "", limit: Limit = 100, offset: Offset = 0) -> list[dict[str, Any]]:
    """Per-question records of one run."""
    return store.traces(run, limit, offset)


@router.get("/trace/{trace_id}", tags=["results"])
def get_trace(trace_id: str, store: StoreDep) -> dict[str, Any]:
    return found(store.trace(trace_id), "Trace")


@router.get("/compare", tags=["results"])
def compare_runs(baseline: str, candidate: str, store: StoreDep) -> dict[str, Any]:
    """Paired retrieval recall comparison with a bootstrap interval."""
    return compare(store, baseline, candidate)


@router.get("/drift", tags=["results"])
def drift() -> dict[str, Any]:
    return drift_report()


@router.get("/application-traces", tags=["application traces"])
def list_application_traces(
    user: UserDep,
    store: StoreDep,
    limit: Limit = 100,
    offset: Offset = 0,
    search: Annotated[str, Query(max_length=200, description="Matches the question, name, project, ID or user")] = "",
    status: Literal["OK", "ERROR"] | None = None,
    since: datetime | None = None,
    signal: Literal["uncited", "unknown", "cut_off"] | None = None,
    project: str | None = None,
    model: str | None = None,
) -> list[schemas.ApplicationTraceSummary]:
    """Your own traces, newest first; admins see everyone's."""
    return store.application_traces(user, limit, offset, search, status, since, signal, project, model)


@router.get("/application-metrics", tags=["application traces"])
def get_application_metrics(
    user: UserDep,
    store: StoreDep,
    days: Annotated[int, Query(ge=1, le=90)] = 7,
    utc_offset: Annotated[
        int, Query(ge=-840, le=840, description="Minutes ahead of UTC; decides when a day starts")
    ] = 0,
) -> schemas.TraceMetrics:
    """Traffic, speed and answer quality of your own traces, or of everyone's for an admin."""
    return store.trace_metrics(user, days, utc_offset)


@router.get("/application-traces/{trace_id}", tags=["application traces"])
def get_application_trace(trace_id: str, user: UserDep, store: StoreDep) -> dict[str, Any]:
    return found(store.application_trace(trace_id, user), "Application trace")


@router.post("/application-traces", status_code=201, tags=["application traces"])
def create_application_trace(
    body: schemas.ApplicationTraceRequest, user: UserDep, store: StoreDep
) -> schemas.Identifier:
    """Store one completed trace of at most 256 KiB, owned by the API key's user."""
    trace = body.payload()
    store.save_application_trace(trace, user["id"])
    return trace
