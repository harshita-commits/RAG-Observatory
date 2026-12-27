"""Validate evaluation requests and turn them into job payloads."""

import importlib.util

from ..evaluation.benchmark import validate
from ..evaluation.experiment import select_cases
from ..evaluation.external import prediction_records, validate_records
from ..limits import MAX_CASES_PER_JOB
from ..llm.providers import require_provider, settings


def check_integrations(mode, ragas, mlflow):
    if mode == "live" or ragas:
        require_provider(generation=mode == "live", judge=ragas)
    provider = settings()["provider"] if (mode == "live" or ragas) else None
    required = (
        (mode == "live" and provider == "openai", "openai"),
        (ragas and provider == "openai", "langchain_openai"),
        (ragas and provider == "ollama", "langchain_ollama"),
        (ragas, "ragas"),
        (mlflow, "mlflow"),
    )
    for needed, module in required:
        if needed and importlib.util.find_spec(module) is None:
            raise ValueError(f"Missing {module}; install requirements.txt in the server environment")


def _integration_flags(request):
    ragas, mlflow = request.get("ragas", False), request.get("mlflow", False)
    if not isinstance(ragas, bool) or not isinstance(mlflow, bool):
        raise ValueError("ragas and mlflow must be booleans")
    return ragas, mlflow


def prepare_experiment(store, request):
    benchmark = validate(store.benchmark(request.get("dataset_id", "")))
    ragas, mlflow = _integration_flags(request)
    options = {
        "strategy": request.get("strategy", "bm25"),
        "top_k": request.get("top_k", 3),
        "split": request.get("split", "dev"),
        "mode": request.get("mode", "offline"),
        "ragas": ragas,
    }
    selected = select_cases(benchmark, **options)
    if len(selected) > MAX_CASES_PER_JOB:
        raise ValueError(f"Selected split must contain at most {MAX_CASES_PER_JOB} labeled questions")
    check_integrations(options["mode"], ragas, mlflow)
    return {
        "kind": "experiment",
        "dataset_id": request["dataset_id"],
        **options,
        "mlflow": mlflow,
        "total": len(selected),
    }


def prepare_external(request, records_validated=False):
    records = request.get("records") if records_validated else validate_records(request.get("records"))
    project, pipeline_config = request.get("project"), request.get("pipeline_config", {})
    if not isinstance(project, str) or not project.strip():
        raise ValueError("project is required")
    if not isinstance(pipeline_config, dict):
        raise ValueError("pipeline_config must be an object")
    ragas, mlflow = _integration_flags(request)
    check_integrations("external", ragas, mlflow)
    return {
        "kind": "external",
        "project": project,
        "records": records,
        "pipeline_config": pipeline_config,
        "ragas": ragas,
        "mlflow": mlflow,
        "total": len(records),
    }


def prepare_predictions(store, request):
    benchmark = store.benchmark(request.get("dataset_id", ""))
    records = prediction_records(benchmark, request.get("split", "test"), request.get("predictions"))
    return prepare_external({**request, "records": records}, records_validated=True)
