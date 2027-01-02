"""Register, import and read benchmark datasets."""

import base64

from ..evaluation.benchmark import load, validate
from ..evaluation.external import benchmark_cases
from ..limits import MAX_CHUNKS, MAX_DATASET_CASES, MAX_FILES
from ..rag.documents import chunks_from_files
from ..storage.database import ROOT


def seed_benchmarks(store):
    store.register_benchmark(load(), validated=True)
    example = ROOT / "examples" / "benchmark.json"
    if example.exists():
        store.register_benchmark(load(example), validated=True)


def register_dataset(store, data):
    validate(data, require_cases=False)
    if len(data["documents"]) > MAX_CHUNKS or len(data["cases"]) > MAX_DATASET_CASES:
        raise ValueError(f"Local dataset limits: {MAX_CHUNKS:,} chunks and {MAX_DATASET_CASES:,} labeled cases")
    return {"id": store.register_benchmark(data, validated=True)}


def _decode_files(files):
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
        raise ValueError(f"Upload 1\u2013{MAX_FILES} files")
    decoded = []
    for file in files:
        if not isinstance(file, dict) or not isinstance(file.get("name"), str):
            raise ValueError("Each file requires a name")
        decoded.append((file["name"], base64.b64decode(file.get("content_base64", ""), validate=True)))
    return decoded


def import_uploads(store, data):
    files = _decode_files(data.get("files"))
    name = data.get("name", "Imported documents")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Dataset name is required")
    try:
        benchmark = chunks_from_files(files, name, data.get("chunk_words", 300), data.get("overlap_words", 50))
    except ValueError:
        raise
    except Exception as exc:
        # Third-party parsers raise many types on corrupt files; expose only the type.
        raise ValueError(f"{type(exc).__name__}: file could not be processed") from exc
    return {"id": store.register_benchmark(benchmark, validated=False), "benchmark": benchmark}


def dataset_questions(store, identifier, split):
    selected = benchmark_cases(store.benchmark(identifier), split)
    return {
        "dataset_id": identifier,
        "split": split,
        "cases": [{"id": case["id"], "question": case["question"]} for case in selected],
    }
