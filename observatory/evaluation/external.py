"""Evaluate outputs from an existing pipeline without invoking its retriever/model."""

import hashlib
import json
import math

from ..llm.integrations import RagasJudge, extract_citations, tracking
from ..llm.providers import require_provider, settings
from .benchmark import required_text, validate
from .runs import (
    format_context,
    log_run,
    new_run,
    retrieval_candidates,
    save_run,
    score_answer,
    summarize_run,
    tracked_run,
)
from .statistics import quantile
from .telemetry import Trace


def validate_records(records):
    if not isinstance(records, list) or not 1 <= len(records) <= 500:
        raise ValueError("Provide between 1 and 500 evaluation records per batch")
    ids = set()
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("Each record must be an object")
        identifier = required_text(row, "case_id")
        if identifier in ids:
            raise ValueError("Duplicate case_id")
        ids.add(identifier)
        for field in ("question", "response", "reference", "slice"):
            required_text(row, field)
        relevant = row.get("relevant_ids")
        if (
            not isinstance(relevant, list)
            or any(not isinstance(i, str) for i in relevant)
            or len(set(relevant)) != len(relevant)
        ):
            raise ValueError("relevant_ids must be a list of unique gold IDs; [] explicitly means unanswerable")
        if (not relevant) != (row["slice"] == "unanswerable"):
            raise ValueError("Unanswerable records require slice=unanswerable and relevant_ids=[]")
        contexts = row.get("contexts")
        if not isinstance(contexts, list):
            raise ValueError("contexts must be a list of {id, text} objects")
        context_ids = set()
        for context in contexts:
            for field in ("id", "text"):
                required_text(context, field)
            if context["id"] in context_ids:
                raise ValueError("Duplicate context ID in one record")
            context_ids.add(context["id"])
        if "latency_ms" in row and (
            isinstance(row["latency_ms"], bool)
            or not isinstance(row["latency_ms"], (int, float))
            or not math.isfinite(row["latency_ms"])
            or row["latency_ms"] < 0
        ):
            raise ValueError("latency_ms must be a finite, nonnegative number")
    return records


def benchmark_cases(benchmark, split):
    validate(benchmark)
    if split not in ("dev", "test"):
        raise ValueError("split must be dev or test")
    selected = [case for case in benchmark["cases"] if case["split"] == split]
    if not 1 <= len(selected) <= 500:
        raise ValueError("Selected split must contain between 1 and 500 labeled questions")
    return selected


def prediction_records(benchmark, split, predictions):
    """Join caller predictions to saved labels without exposing labels to generation."""
    selected = benchmark_cases(benchmark, split)
    if not isinstance(predictions, list) or not 1 <= len(predictions) <= 500:
        raise ValueError("Provide between 1 and 500 predictions")
    cases = {case["id"]: case for case in selected}
    seen, records = set(), []
    for prediction in predictions:
        if not isinstance(prediction, dict):
            raise ValueError("Each prediction must be an object")
        identifier = required_text(prediction, "case_id")
        if identifier in seen:
            raise ValueError("Duplicate case_id")
        if identifier not in cases:
            raise ValueError(f"Unknown case_id for selected split: {identifier}")
        if set(prediction) - {"case_id", "response", "contexts", "latency_ms"}:
            raise ValueError(
                "Predictions accept only case_id, response, contexts and optional latency_ms; labels come from the saved benchmark"
            )
        seen.add(identifier)
        case = cases[identifier]
        records.append({**prediction, **{key: case[key] for key in ("question", "reference", "relevant_ids", "slice")}})
    if seen != set(cases):
        raise ValueError(
            "Submit exactly one prediction for every question in the selected split; missing case_ids: "
            + ", ".join(sorted(set(cases) - seen))
        )
    return validate_records(records)


def _gold_fingerprint(project, records):
    # Pair evaluations by gold labels, not predictions. The caller must use stable
    # evidence IDs tied to an unchanged corpus version across configurations.
    keys = ("case_id", "question", "reference", "relevant_ids", "slice")
    gold = sorted([{k: row[k] for k in keys} for row in records], key=lambda r: r["case_id"])
    return hashlib.sha256(json.dumps({"project": project, "gold": gold}, sort_keys=True).encode()).hexdigest()


def _external_config(project, records, pipeline_config, ragas):
    models = settings() if ragas else {}
    return {
        "strategy": "external",
        "top_k": max(len(r["contexts"]) for r in records),
        "split": "external",
        "mode": "external",
        "ragas": ragas,
        "prompt_version": "caller-managed",
        "provider": models.get("provider", "caller-managed"),
        "generator_model": "caller-managed",
        "judge_model": models.get("judge_model"),
        "embedding_model": models.get("embedding_model"),
        "project": project,
        "pipeline_config": pipeline_config,
    }


def _new_result(row, project, pipeline_config, trace_id):
    return {
        "trace_id": trace_id,
        "request_id": trace_id,
        "case_id": row["case_id"],
        "question": row["question"],
        "slice": row["slice"],
        "reference": row["reference"],
        "relevant_ids": row["relevant_ids"],
        "answer": row["response"],
        "retrieved": row["contexts"],
        "citations": extract_citations(row["response"]),
        "status": "OK",
        "flags": [],
        "metrics": {},
        "content": {
            "question": row["question"],
            "reference_answer": row["reference"],
            "retrieved_context": format_context(row["contexts"]),
            "answer": row["response"],
        },
        "request_metadata": {
            "case_id": row["case_id"],
            "project": project,
            "configuration": pipeline_config,
            "source": "external-predictions",
        },
        "retrieval_candidates": retrieval_candidates(row["contexts"]),
        "model_attempts": [],
        "source_latency_ms": row.get("latency_ms"),
        "usage": {
            "input_tokens": None,
            "output_tokens": None,
            "model": "caller-managed",
            "token_source": "not_reported",
            "generator_cost_usd": None,
        },
    }


def _score(trace, result):
    with trace.span("evaluate.retrieval_and_proxies", "EVALUATOR") as span:
        relevant = result["relevant_ids"]
        metrics, abstained = score_answer(
            result["answer"], result["reference"], result["retrieved"], relevant, result["citations"]
        )
        flags = (
            ("retrieval_miss", relevant and metrics["recall_at_k"] < 1),
            ("abstained", abstained),
            ("unsupported_answer", not relevant and not abstained),
        )
        result["flags"].extend(name for name, raised in flags if raised)
        result["metrics"] = metrics
        span["outputs"] = metrics.copy()


def _judge(trace, result, judge):
    with trace.span("evaluate.ragas", "EVALUATOR") as span:
        contexts = [d["text"] for d in result["retrieved"]]
        scores = judge.score(result["question"], result["answer"], contexts, result["reference"])
        result["metrics"].update(scores)
        span["outputs"] = scores


def evaluate_record(row, project, pipeline_config, mlflow=None, judge=None):
    trace = Trace(mlflow)
    result = _new_result(row, project, pipeline_config, trace.id)
    inputs = {
        "case_id": row["case_id"],
        "question": row["question"],
        "caller_reported_pipeline_latency_ms": row.get("latency_ms"),
    }
    try:
        with trace.span("evaluate.external", "EVALUATOR", inputs) as root:
            _score(trace, result)
            if judge and row["relevant_ids"]:
                _judge(trace, result, judge)
            root["outputs"] = {"answer": result["answer"], "metrics": result["metrics"]}
    except Exception as exc:
        result.update(status="ERROR", error_type=type(exc).__name__)
        result["flags"].append("pipeline_error")
    result["spans"] = trace.spans
    result["latency_ms"] = trace.spans[0]["duration_ms"]
    return result


def evaluate_external(store, project, records, pipeline_config=None, use_ragas=False, use_mlflow=False, progress=None):
    validate_records(records)
    if not isinstance(project, str) or not project.strip():
        raise ValueError("project is required")
    if use_ragas:
        require_provider(judge=True)
    judge = RagasJudge() if use_ragas else None
    mlflow = tracking() if use_mlflow else None
    pipeline_config = pipeline_config or {}
    config = _external_config(project, records, pipeline_config, use_ragas)
    dataset = {
        "name": project,
        "documents": len({c["id"] for r in records for c in r["contexts"]}),
        "cases": len(records),
        "source": "external",
    }
    run = new_run(
        config,
        _gold_fingerprint(project, records),
        dataset,
        "Caller-provided labels and predictions; validate stable corpus IDs and independent test design.",
    )
    with tracked_run(mlflow, f"external-{project}", run):
        if mlflow:
            mlflow.log_params({"project": project, "mode": "external", "ragas": use_ragas})
            mlflow.log_dict(config, "pipeline_config.json")
        results = []
        for index, row in enumerate(records, 1):
            results.append(evaluate_record(row, project, pipeline_config, mlflow, judge))
            if progress:
                progress(index, len(records))
        summarize_run(run, results)
        reported = [r["source_latency_ms"] for r in results if r["source_latency_ms"] is not None]
        run["summary"]["source_pipeline_p95_ms"] = quantile(reported, 0.95)
        run["summary"]["source_latency_n"] = len(reported)
        run["gates"] = {"pipeline_errors": {"passed": run["summary"]["error_rate"] == 0, "threshold": 0}}
        if mlflow:
            log_run(mlflow, run)
        save_run(store, run, results)
    return run
