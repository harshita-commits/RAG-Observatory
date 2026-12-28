"""Shared strategies, splits, abstention phrases, and local resource bounds."""

from typing import Literal

Strategy = Literal["tfidf", "bm25", "rrf"]
Split = Literal["dev", "test"]

STRATEGIES: tuple[Strategy, ...] = ("tfidf", "bm25", "rrf")
SPLITS: tuple[Split, ...] = ("dev", "test")

ABSTENTION_TEXT = "I do not know based on the available evidence."
ABSTENTION_MARKER = "i do not know"

MAX_FILE_MIB = 10
MAX_FILE_BYTES = MAX_FILE_MIB * 1024 * 1024
MAX_UPLOAD_MIB = 20
MAX_UPLOAD_BYTES = MAX_UPLOAD_MIB * 1024 * 1024
MAX_BODY_BYTES = 30 * 1024 * 1024
MAX_FILES = 100
MAX_ARCHIVE_ENTRIES = 10_000
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024

MAX_CHUNKS = 10_000
MAX_DATASET_CASES = 1_000
MAX_CASES_PER_JOB = 500
MAX_PENDING_JOBS = 8
MAX_JOB_ATTEMPTS = 3
SIGN_IN_ATTEMPTS_PER_5_MINUTES = 10
REQUESTS_PER_MINUTE = 600

MAX_TRACE_BYTES = 256 * 1024
MAX_SPANS = 100
MAX_CANDIDATES = 100
MAX_ATTEMPTS = 20
MAX_CONTENT_CHARS = 20_000

LIMITS = {
    "file_mib": MAX_FILE_MIB,
    "total_upload_mib": MAX_UPLOAD_MIB,
    "chunks": MAX_CHUNKS,
    "cases_per_job": MAX_CASES_PER_JOB,
    "pending_jobs": MAX_PENDING_JOBS,
    "workers": 1,
}
