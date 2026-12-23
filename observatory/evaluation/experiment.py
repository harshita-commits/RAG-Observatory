"""Run labeled questions through the built-in pipeline and score every answer."""

import os
import re
import time

from ..llm.integrations import PROMPT_VERSION, SYSTEM_PROMPT, RagasJudge, build_prompt, generate, tracking
from ..llm.providers import require_provider, settings
from ..rag.retrieval import Retriever, extract_answer, tokens
from .benchmark import fingerprint, validate
from .benchmark import load as load_benchmark
from .dataset import cases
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
from .statistics import paired_delta, psi
from .telemetry import Trace

STRATEGIES = {"bm25", "tfidf", "rrf"}
INJECTION_PATTERN = re.compile(r"ignore previous|disregard the rules|reveal secrets|disclose passwords", re.I)
COMPARABLE_CONFIG = ("split", "mode", "ragas", "generator_model", "judge_model", "embedding_model", "prompt_version")


def select_cases(benchmark, strategy, top_k, split, mode, ragas):
    """Validate one experiment configuration and return the questions it covers."""
    if strategy not in STRATEGIES or mode not in {"offline", "live"} or split not in {"dev", "test"}:
        raise ValueError("Invalid strategy, mode or split")
    selected = [c for c in benchmark["cases"] if c["split"] == split]
    if not selected:
        raise ValueError(f"No labeled cases in the {split} split")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= len(benchmark["documents"]):
        raise ValueError("top_k must be an integer between 1 and the corpus chunk count")
    if ragas and mode != "live":
        raise ValueError("Built-in RAGAS runs require live generation mode; offline proxies are explicitly separate")
    return selected


def _new_record(case, config, trace_id):
    return {
        "trace_id": trace_id,
        "request_id": trace_id,
        "case_id": case["id"],
        "question": case["question"],
        "slice": case["slice"],
        "reference": case["reference"],
        "relevant_ids": case["relevant_ids"],
        "status": "OK",
        "metrics": {},
        "answer": "",
        "retrieved": [],
        "citations": [],
        "flags": [],
        "content": {},
        "request_metadata": {"case_id": case["id"], "configuration": config, "prompt_version": PROMPT_VERSION},
        "retrieval_candidates": [],
        "model_attempts": [],
        "usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "model": "extractive",
            "token_source": "estimated",
            "generator_cost_usd": 0 if config["mode"] == "offline" else None,
        },
    }


def _guard_input(trace, record):
    with trace.span("guard.input", "GUARDRAIL") as span:
        detected = bool(INJECTION_PATTERN.search(record["question"]))
        if detected:
            record["flags"].append("instruction_override_pattern")
        span["outputs"] = {
            "instruction_override_pattern": detected,
            "action": "isolate_question_from_system_prompt",
        }


def _retrieve(trace, record, retriever, config):
    with trace.span("retrieve." + config["strategy"], "RETRIEVER", {"top_k": config["top_k"]}) as span:
        docs = retriever.search(record["question"], config["strategy"], config["top_k"])
        record["retrieved"] = docs
        record["retrieval_candidates"] = retrieval_candidates(docs)
        span["outputs"] = {"documents": docs}
    record["content"] = {
        "question": record["question"],
        "reference_answer": record["reference"],
        "retrieved_context": format_context(docs),
        "prompt": build_prompt(record["question"], docs),
        "answer": "",
    }


def _generation_cost(usage):
    if "INPUT_USD_PER_MILLION" not in os.environ or "OUTPUT_USD_PER_MILLION" not in os.environ:
        return None
    return (
        usage["input_tokens"] * float(os.environ["INPUT_USD_PER_MILLION"])
        + usage["output_tokens"] * float(os.environ["OUTPUT_USD_PER_MILLION"])
    ) / 1e6


def _generate_live(record, config):
    started = time.perf_counter()
    answer, citations, usage = generate(record["question"], record["retrieved"])
    record["model_attempts"].append(
        {
            **usage,
            "attempt": 1,
            "latency_ms": (time.perf_counter() - started) * 1000,
            "provider": config["provider"],
            "status": "OK",
        }
    )
    record["usage"].update(usage, token_source="provider", generator_cost_usd=_generation_cost(usage))
    return answer, citations


def _generate_offline(record):
    docs = record["retrieved"]
    answer, citations = extract_answer(record["question"], docs)
    record["usage"].update(
        input_tokens=len(tokens(record["question"] + " ".join(d["text"] for d in docs))),
        output_tokens=len(tokens(answer)),
    )
    return answer, citations


def _generate(trace, record, config):
    with trace.span("generate." + config["mode"], "LLM", {"prompt_version": PROMPT_VERSION}) as span:
        answer, citations = _generate_live(record, config) if config["mode"] == "live" else _generate_offline(record)
        record.update(answer=answer, citations=citations)
        record["content"]["answer"] = answer
        span["outputs"] = {"answer": answer, "citations": citations, "usage": record["usage"]}


def _score(trace, record):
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


def _judge(trace, record, judge, config):
    with trace.span("evaluate.ragas", "EVALUATOR", {"judge_model": config["judge_model"]}) as span:
        # Context recall has no meaningful reference evidence for unanswerables.
        if not record["relevant_ids"]:
            span["outputs"] = {"skipped": "unanswerable; evaluated separately for abstention"}
            return
        contexts = [d["text"] for d in record["retrieved"]]
        scores = judge.score(record["question"], record["answer"], contexts, record["reference"])
        record["metrics"].update(scores)
        span["outputs"] = scores


def execute_case(case, retriever, config, mlflow=None, judge=None):
    trace = Trace(mlflow)
    record = _new_record(case, config, trace.id)
    started = time.perf_counter()
    inputs = {"question": case["question"], "case_id": case["id"], "config": config}
    try:
        with trace.span("rag.request", inputs=inputs) as root:
            _guard_input(trace, record)
            _retrieve(trace, record, retriever, config)
            _generate(trace, record, config)
            _score(trace, record)
            if judge:
                _judge(trace, record, judge, config)
            root["outputs"] = {key: record[key] for key in ("answer", "metrics", "flags")}
    except Exception as exc:
        record.update(status="ERROR", error_type=type(exc).__name__)
        record["flags"].append("pipeline_error")
    record["latency_ms"] = (time.perf_counter() - started) * 1000
    record["spans"] = trace.spans
    return record


def _experiment_config(strategy, top_k, split, mode, ragas):
    live = mode == "live"
    models = settings() if live or ragas else {}
    return {
        "strategy": strategy,
        "top_k": top_k,
        "split": split,
        "mode": mode,
        "ragas": ragas,
        "prompt_version": PROMPT_VERSION,
        "provider": models["provider"] if live else "offline",
        "generator_model": models["generator_model"] if live else "extractive",
        "judge_model": models["judge_model"] if ragas else None,
        "embedding_model": models["embedding_model"] if ragas else None,
    }


def _quality_gates(summary):
    recall = (summary.get("recall_at_k") or {}).get("mean")
    abstention = (summary.get("abstention_accuracy") or {}).get("mean")
    return {
        "recall_at_k": {"passed": recall is not None and recall >= 0.9, "threshold": 0.9},
        "pipeline_errors": {"passed": summary["error_rate"] == 0, "threshold": 0},
        "unanswerable_abstention": {"passed": abstention == 1, "threshold": 1},
    }


def run_experiment(
    store,
    strategy="bm25",
    top_k=3,
    split="dev",
    mode="offline",
    use_mlflow=False,
    use_ragas=False,
    dataset_path=None,
    benchmark_data=None,
    progress=None,
):
    benchmark = validate(benchmark_data) if benchmark_data is not None else load_benchmark(dataset_path)
    selected = select_cases(benchmark, strategy, top_k, split, mode, use_ragas)
    if mode == "live":
        require_provider(generation=True, judge=use_ragas)
    mlflow = tracking() if use_mlflow else None
    judge = RagasJudge() if use_ragas else None
    config = _experiment_config(strategy, top_k, split, mode, use_ragas)
    dataset = {
        "name": benchmark["name"],
        "documents": len(benchmark["documents"]),
        "cases": len(benchmark["cases"]),
        "source": "custom" if dataset_path or benchmark_data else "bundled",
        "ingestion": benchmark.get("ingestion"),
    }
    run = new_run(
        config,
        fingerprint(benchmark),
        dataset,
        "Question-level bootstrap intervals do not establish production performance. "
        "Validate on a sufficiently large, independent test set.",
    )
    with tracked_run(mlflow, f"{strategy}-k{top_k}-{split}-{mode}", run):
        if mlflow:
            mlflow.log_params({k: str(v) for k, v in config.items()})
            mlflow.set_tags(
                {
                    "dataset_sha256": run["dataset_sha256"],
                    "code_sha256": run["code_sha256"],
                    "observatory.run_id": run["id"],
                }
            )
        retriever = Retriever(benchmark["documents"])
        records = []
        for index, case in enumerate(selected, 1):
            records.append(execute_case(case, retriever, config, mlflow, judge))
            if progress:
                progress(index, len(selected))
        summarize_run(run, records)
        run["gates"] = _quality_gates(run["summary"])
        if mlflow:
            log_run(mlflow, run)
            mlflow.log_dict(benchmark, "benchmark.json")
            mlflow.log_text(SYSTEM_PROMPT, "system_prompt.txt")
        save_run(store, run, records)
    return run


def compare(store, baseline_id, candidate_id):
    a, b = store.run(baseline_id), store.run(candidate_id)
    if (
        a["dataset_sha256"] != b["dataset_sha256"]
        or a["config"].get("provider") != b["config"].get("provider")
        or any(a["config"][k] != b["config"][k] for k in COMPARABLE_CONFIG)
    ):
        raise ValueError("Compare runs with the same benchmark, split, generation mode and evaluator configuration")
    left, right = store.traces(baseline_id), store.traces(candidate_id)
    if any(r["status"] != "OK" for r in left + right):
        raise ValueError(
            "Fix failed requests before comparing experiments; complete-case selection would bias the result"
        )
    if {r["case_id"] for r in left} != {r["case_id"] for r in right}:
        raise ValueError("Paired comparisons require identical case IDs")
    delta = paired_delta(left, right, "recall_at_k")
    if delta is None:
        raise ValueError("Paired retrieval comparison needs at least one answerable question")
    return {
        "baseline": baseline_id,
        "candidate": candidate_id,
        "metric": "recall_at_k",
        "paired_delta": delta,
        "interpretation": "Candidate minus baseline; 95% paired percentile bootstrap CI, 2000 draws, seed 42. "
        "Small benchmark; exploratory, no multiple-testing correction.",
    }


def drift_report():
    lengths = {split: [len(tokens(c["question"])) for c in cases(split)] for split in ("dev", "test")}
    return {
        "feature": "query length in content tokens",
        "baseline": "authored dev split",
        "current": "authored test split",
        "psi": psi(lengths["dev"], lengths["test"]),
        "warning": "Cross-split descriptive comparison, not evidence of production drift. Only 12 queries per cohort.",
    }
