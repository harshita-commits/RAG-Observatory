"""PostgreSQL connection and schema shared by the API, the worker and the CLI."""

import os
import threading
from contextlib import contextmanager
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from ..errors import UnavailableError
from ..llm.client import EMBEDDING_DIMENSIONS

ROOT = Path(__file__).resolve().parents[2]
LOCAL_DSN = "postgresql://rag_observatory:rag_observatory@127.0.0.1:5433/rag_observatory"
# Payloads use JSON rather than JSONB to keep key order and every valid string exactly.
SCHEMA = f"""
SELECT pg_advisory_xact_lock(hashtext(current_schema() || '.schema'));
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    salt BYTEA NOT NULL,
    password_hash BYTEA NOT NULL
);
-- Browser sessions have an expiry; API keys have a name.
CREATE TABLE IF NOT EXISTS tokens (
    id TEXT PRIMARY KEY,
    hash TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL REFERENCES users ON DELETE CASCADE,
    name TEXT,
    expires_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL,
    payload JSON NOT NULL
);
CREATE TABLE IF NOT EXISTS traces (
    position BIGINT GENERATED ALWAYS AS IDENTITY,
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs ON DELETE CASCADE,
    payload JSON NOT NULL
);
CREATE INDEX IF NOT EXISTS traces_run ON traces (run_id, position);
CREATE TABLE IF NOT EXISTS benchmarks (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    documents INTEGER NOT NULL,
    dev_cases INTEGER NOT NULL,
    test_cases INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    payload JSON NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'QUEUED',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    attempts INTEGER NOT NULL DEFAULT 0,
    progress INTEGER NOT NULL DEFAULT 0,
    total INTEGER NOT NULL DEFAULT 0,
    request JSON NOT NULL,
    run_id TEXT,
    gates JSON,
    error TEXT
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs (status, created_at);
CREATE TABLE IF NOT EXISTS application_traces (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    name TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    duration_ms DOUBLE PRECISION NOT NULL,
    status TEXT NOT NULL,
    payload JSON NOT NULL
);
CREATE INDEX IF NOT EXISTS application_traces_started ON application_traces (started_at DESC, id DESC);
ALTER TABLE users ADD COLUMN IF NOT EXISTS admin BOOLEAN NOT NULL DEFAULT false;
-- Traces of a removed user stay visible to admins only.
ALTER TABLE application_traces ADD COLUMN IF NOT EXISTS user_id TEXT REFERENCES users ON DELETE SET NULL;
-- Derived from the payload on save; the API fills in missing ones when it starts.
ALTER TABLE application_traces ADD COLUMN IF NOT EXISTS signals JSONB;
CREATE TABLE IF NOT EXISTS collections (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL REFERENCES collections ON DELETE CASCADE,
    name TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    vision BOOLEAN NOT NULL,
    status TEXT NOT NULL DEFAULT 'QUEUED',
    error TEXT,
    job_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (collection_id, sha256)
);
CREATE TABLE IF NOT EXISTS chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents ON DELETE CASCADE,
    kind TEXT NOT NULL,
    citation TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding vector({EMBEDDING_DIMENSIONS}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);
"""


class Database:
    """Creates missing tables on the first connection of each process."""

    def __init__(self, dsn=None):
        self.dsn = dsn or os.environ.get("DATABASE_URL", LOCAL_DSN)
        self._ready = False
        self._lock = threading.Lock()

    @contextmanager
    def connect(self):
        """One transaction: committed on success, rolled back on error."""
        try:
            connection = psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5)
        except psycopg.OperationalError as exc:
            raise UnavailableError("The database is unavailable; start PostgreSQL and check DATABASE_URL") from exc
        with connection:
            with self._lock:
                if not self._ready:
                    connection.execute(SCHEMA)
                    connection.commit()
                    self._ready = True
            try:
                yield connection
            except psycopg.DataError as exc:
                raise ValueError("The request contains a value that cannot be stored") from exc
