"""API endpoints. Handlers are synchronous, so FastAPI runs them in its thread pool."""

import importlib.util
import os
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request

from ..errors import NotFoundError
from ..evaluation.experiment import compare, drift_report
from ..llm.providers import capabilities
from ..rag.documents import FORMATS
from ..services.datasets import dataset_questions, import_uploads, register_dataset
from . import schemas
from .dependencies import JobsDep, StoreDep
from .security import require_token

OPTIONAL_MODULES = ("mlflow", "ragas", "openai", "pymupdf", "docx", "pptx", "openpyxl")
LIMITS = {
    "file_mib": 10,
    "total_upload_mib": 20,
    "chunks": 10000,
    "cases_per_job": 500,
    "pending_jobs": 8,
    "workers": 1,
}

router = APIRouter(responses={"4XX": {"model": schemas.ErrorResponse}})
write = APIRouter(dependencies=[Depends(require_token)])


Limit = Annotated[int, Query(ge=0, le=200)]
Offset = Annotated[int, Query(ge=0, le=10_000_000)]


def found(value, label):
    if value is None:
        raise NotFoundError(f"{label} not found")
    return value


@router.get("/session", tags=["session"])
def session(request: Request, token_only: bool = False) -> dict[str, Any]:
    """Session token for write requests, plus parser/provider capabilities and limits."""
    token = {"token": request.app.state.token}
    if token_only:
        return token
    return {
        **token,
        "formats": sorted(FORMATS),
        "limits": LIMITS,
        "capabilities": {
            **capabilities(),
            "openai_key_configured": bool(os.environ.get("OPENAI_API_KEY")),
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


@write.post("/datasets", status_code=201, tags=["datasets"])
def create_dataset(body: schemas.DatasetRequest, store: StoreDep) -> schemas.Identifier:
    """Register an immutable benchmark; its ID is derived from its content."""
    return register_dataset(store, body.payload())


@write.post("/uploads", status_code=201, tags=["datasets"])
def upload_documents(body: schemas.UploadRequest, store: StoreDep) -> schemas.UploadResponse:
    """Extract and chunk files into an unlabeled benchmark."""
    return import_uploads(store, body.payload())


@write.post("/experiments", status_code=202, tags=["jobs"], response_model_exclude_unset=True)
def submit_experiment(body: schemas.ExperimentRequest, jobs: JobsDep) -> schemas.Job:
    """Queue a built-in RAG experiment on a registered benchmark."""
    return jobs.submit_experiment(body.payload())


@write.post("/evaluations", status_code=202, tags=["jobs"], response_model_exclude_unset=True)
def submit_evaluation(body: schemas.EvaluationRequest, jobs: JobsDep) -> schemas.Job:
    """Queue evaluation of outputs from an existing pipeline."""
    return jobs.submit_external(body.payload())


@write.post("/predictions", status_code=202, tags=["jobs"], response_model_exclude_unset=True)
def submit_predictions(body: schemas.PredictionRequest, jobs: JobsDep) -> schemas.Job:
    """Join predictions to a saved benchmark's labels and queue their evaluation."""
    return jobs.submit_predictions(body.payload())


@router.get("/jobs", tags=["jobs"], response_model_exclude_unset=True)
def list_jobs(store: StoreDep) -> list[schemas.Job]:
    return store.jobs()


@router.get("/jobs/{job_id}", tags=["jobs"], response_model_exclude_unset=True)
def get_job(job_id: str, store: StoreDep) -> schemas.Job:
    return store.job(job_id)


@router.get("/runs", tags=["results"])
def list_runs(store: StoreDep, limit: Limit = 100, offset: Offset = 0) -> list[dict[str, Any]]:
    return store.runs(limit, offset)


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
    store: StoreDep, limit: Limit = 100, offset: Offset = 0
) -> list[schemas.ApplicationTraceSummary]:
    return store.application_traces(limit, offset)


@router.get("/application-traces/{trace_id}", tags=["application traces"])
def get_application_trace(trace_id: str, store: StoreDep) -> dict[str, Any]:
    return found(store.application_trace(trace_id), "Application trace")


@write.post("/application-traces", status_code=201, tags=["application traces"])
def create_application_trace(body: schemas.ApplicationTraceRequest, store: StoreDep) -> schemas.Identifier:
    """Store one completed trace of at most 256 KiB."""
    trace = body.payload()
    store.save_application_trace(trace)
    return trace


router.include_router(write)
