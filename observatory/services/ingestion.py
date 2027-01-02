"""Accept uploaded files and turn them into searchable chunks."""

import hashlib
from pathlib import Path

from ..errors import JobCancelledError, UnavailableError
from ..llm.client import embed
from ..llm.providers import capabilities, settings
from ..rag.chunking import make_chunks
from ..rag.documents import validate_upload_bytes
from ..rag.extraction import FORMATS, extract_elements


def add_document(documents, store, collection_id, name, content, vision):
    """Store one file and queue its ingestion."""
    name = Path(name.replace("\\", "/")).name
    suffix = Path(name).suffix.lower()
    if suffix not in FORMATS:
        raise ValueError(f"Unsupported format. Supported: {', '.join(sorted(FORMATS))}")
    if not content:
        raise ValueError("The file is empty")
    validate_upload_bytes(suffix, content)
    if vision and not capabilities()["vision_ready"]:
        raise ValueError(
            f"The vision model {settings()['vision_model']} is not available; pull it or upload without vision"
        )
    document = documents.create_document(collection_id, name, hashlib.sha256(content).hexdigest(), vision)
    try:
        path = documents.path(document)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        job = store.enqueue({"kind": "ingestion", "document_id": document["id"], "total": 1})
    except Exception:
        documents.delete_document(document["id"])
        raise
    documents.set_job(document["id"], job["id"])
    return {**document, "job_id": job["id"]}


def ingest_document(documents, document_id, progress):
    document = documents.document(document_id)
    documents.set_status(document_id, "PROCESSING")
    try:
        # Extraction reports page counts; indexing is the final step.
        steps = 1

        def report(done, total):
            nonlocal steps
            steps = total
            progress(done, total)

        elements = extract_elements(documents.path(document), document["name"], document["vision"], report)
        chunks = make_chunks(elements)
        vectors = embed([chunk["text"] for chunk in chunks], "document")
        progress(steps, steps)
        documents.save_chunks(document_id, chunks, vectors, settings()["embedding_model"])
    except Exception as exc:
        # Parser errors can quote document content; only messages written here are shown.
        known = isinstance(exc, (ValueError, UnavailableError, JobCancelledError)) and type(exc).__module__ in (
            "builtins",
            "observatory.errors",
        )
        documents.set_status(
            document_id, "FAILED", str(exc) if known else f"{type(exc).__name__} while reading the file"
        )
        raise
