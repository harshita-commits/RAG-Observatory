"""Building, scoring, tracking and saving runs, shared by every evaluator."""

import hashlib
import json
import platform
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from ..limits import ABSTENTION_MARKER
from .statistics import interval, lexical_f1, quantile, retrieval_metrics

PACKAGE = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def code_fingerprint():
    digest = hashlib.sha256()
    for path in sorted(PACKAGE.rglob("*.py")):
        digest.update(path.relative_to(PACKAGE).as_posix().encode() + path.read_bytes())
    return digest.hexdigest()


def new_run(config, dataset_hash, dataset, warning):
    return {
        "id": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "dataset_sha256": dataset_hash,
        "code_sha256": code_fingerprint(),
        "python": platform.python_version(),
        "dataset": dataset,
        "mlflow_run_id": None,
        "sample_size_warning": warning,
    }


def retrieval_candidates(documents):
    return [
        {
            "rank": rank,
            "chunk_id": doc["id"],
            "source": doc.get("source"),
            "score": doc.get("score"),
            "text": doc["text"],
            "selected": True,
        }
        for rank, doc in enumerate(documents, 1)
    ]


def score_answer(answer, reference, documents, relevant_ids, citations):
    """Return deterministic metrics and whether the answer abstained."""
    retrieved_ids = [d["id"] for d in documents]
    abstained = ABSTENTION_MARKER in answer.lower()
    metrics = retrieval_metrics(retrieved_ids, relevant_ids)
    # Surface validity of citation IDs is not a semantic faithfulness score.
    metrics["citation_validity_proxy"] = (
        sum(c in set(retrieved_ids) for c in citations) / len(citations) if citations else None
    )
    metrics["lexical_f1_proxy"] = lexical_f1(answer, reference)
    metrics["abstention_accuracy"] = float(abstained) if not relevant_ids else None
    return metrics, abstained


def record_score(trace, record):
    with trace.span("evaluate.retrieval_and_proxies", "EVALUATOR") as span:
        relevant = record["relevant_ids"]
        metrics, abstained = score_answer(
            record["answer"], record["reference"], record["retrieved"], relevant, record["citations"]
        )
        flags = (
            ("abstained", abstained),
            ("retrieval_miss", relevant and metrics["recall_at_k"] < 1),
            ("false_abstention", relevant and abstained),
            ("unsupported_answer", not relevant and not abstained),
        )
        record["flags"].extend(name for name, raised in flags if raised)
        record["metrics"] = metrics
        span["outputs"] = metrics.copy()


def record_ragas(trace, record, judge, judge_model=None):
    inputs = {"judge_model": judge_model} if judge_model else None
    with trace.span("evaluate.ragas", "EVALUATOR", inputs) as span:
        # Context recall has no meaningful reference evidence for unanswerables.
        if not record["relevant_ids"]:
            span["outputs"] = {"skipped": "unanswerable; evaluated separately for abstention"}
            return
        contexts = [d["text"] for d in record["retrieved"]]
        scores = judge.score(record["question"], record["answer"], contexts, record["reference"])
        record["metrics"].update(scores)
        span["outputs"] = scores


def _total(records, key):
    values = [r["usage"][key] for r in records]
    return None if any(v is None for v in values) else sum(values)


def summarize(records):
    valid = [r for r in records if r["status"] == "OK"]
    keys = sorted({k for r in valid for k in r["metrics"]})
    summary = {k: interval([r["metrics"][k] for r in valid if r["metrics"].get(k) is not None]) for k in keys}
    elapsed = [r["latency_ms"] for r in records]
    summary.update(
        latency_p50_ms=quantile(elapsed, 0.5),
        latency_p95_ms=quantile(elapsed, 0.95),
        error_rate=1 - len(valid) / max(len(records), 1),
        requests=len(records),
        input_tokens=_total(records, "input_tokens"),
        output_tokens=_total(records, "output_tokens"),
        generator_cost_usd=_total(records, "generator_cost_usd"),
    )
    return summary


def summarize_run(run, records):
    run["summary"] = summarize(records)
    slices = sorted({r["slice"] for r in records})
    run["slices"] = {s: summarize([r for r in records if r["slice"] == s]) for s in slices}
    run["status"] = "FAILED" if any(r["status"] != "OK" for r in records) else "COMPLETE"


@contextmanager
def tracked_run(mlflow, name, run):
    """Keep one MLflow run open for the block; anything but a complete run is FAILED."""
    if not mlflow:
        yield
        return
    remote = mlflow.start_run(run_name=name)
    complete = False
    try:
        run["mlflow_run_id"] = remote.info.run_id
        yield
        complete = run.get("status") == "COMPLETE"
    finally:
        mlflow.end_run(status="FINISHED" if complete else "FAILED")


def log_run(mlflow, run):
    for key, value in run["summary"].items():
        if isinstance(value, dict):
            mlflow.log_metric(key, value["mean"])
        elif isinstance(value, (float, int)):
            mlflow.log_metric(key, value)
    mlflow.log_dict(run, "report.json")


def save_run(store, run, records):
    store.save(run, records)
    reports = store.path.parent / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    report = json.dumps({"run": run, "records": records}, indent=2, allow_nan=False)
    (reports / f"{run['id']}.json").write_text(report, encoding="utf-8")
