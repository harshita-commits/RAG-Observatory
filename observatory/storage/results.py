"""Experiment runs, traces, benchmarks and the job queue."""

import json
import uuid

from psycopg.types.json import Json

from ..application_traces import validate_application_trace
from ..errors import ConflictError, JobCancelledError, NotFoundError, QueueFullError
from ..evaluation.benchmark import fingerprint, validate
from ..limits import MAX_JOB_ATTEMPTS, MAX_PENDING_JOBS

JOB = "id, status, created_at, progress, total, run_id, gates, error"
# A document waiting for a job that will not finish must accept a new upload.
RELEASE_DOCUMENTS = """
UPDATE documents SET status = 'FAILED', error = 'Ingestion was cancelled or interrupted; retry its job or upload again'
FROM jobs WHERE jobs.id = documents.job_id AND jobs.status IN ('FAILED', 'CANCELLED')
AND documents.status IN ('QUEUED', 'PROCESSING')
"""


class Store:
    def __init__(self, database):
        self.connect = database.connect

    def _payload(self, table, identifier):
        with self.connect() as db:
            row = db.execute(f"SELECT payload FROM {table} WHERE id = %s", (identifier,)).fetchone()
        return row["payload"] if row else None

    def save(self, run, traces):
        # A failed batch cannot leave a partial experiment in the dashboard.
        with self.connect() as db:
            db.execute("INSERT INTO runs VALUES (%s, %s, %s)", (run["id"], run["created_at"], Json(run)))
            db.cursor().executemany(
                "INSERT INTO traces (id, run_id, payload) VALUES (%s, %s, %s)",
                [(t["trace_id"], run["id"], Json(t)) for t in traces],
            )

    def runs(self, limit=100, offset=0):
        with self.connect() as db:
            rows = db.execute("SELECT payload FROM runs ORDER BY created_at DESC LIMIT %s OFFSET %s", (limit, offset))
            return [row["payload"] for row in rows]

    def run(self, run_id):
        run = self._payload("runs", run_id)
        if not run:
            raise NotFoundError("Run not found")
        return run

    def traces(self, run_id, limit=None, offset=0):
        with self.connect() as db:
            rows = db.execute(
                "SELECT payload FROM traces WHERE run_id = %s ORDER BY position LIMIT %s OFFSET %s",
                (run_id, limit, offset),
            )
            return [row["payload"] for row in rows]

    def trace(self, trace_id):
        return self._payload("traces", trace_id)

    def save_application_trace(self, trace, user_id):
        validate_application_trace(trace)
        summary = [trace[key] for key in ("id", "project", "name", "started_at", "duration_ms", "status")]
        with self.connect() as db:
            db.execute(
                "INSERT INTO application_traces (id, project, name, started_at, duration_ms, status, payload, user_id) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (*summary, Json(trace), user_id),
            )

    def application_traces(self, viewer, limit=100, offset=0, search="", status=None, since=None):
        """Summaries of the traces this user may see: their own, or everyone's for an admin."""
        with self.connect() as db:
            rows = db.execute(
                "SELECT t.id, t.project, t.name, t.started_at, t.duration_ms, t.status, users.email AS user, "
                "t.payload->'content'->'question' AS question, t.payload->'model_attempts'->-1 AS attempt "
                "FROM application_traces t LEFT JOIN users ON users.id = t.user_id "
                "WHERE (%(admin)s OR t.user_id = %(id)s) "
                "AND (%(status)s::text IS NULL OR t.status = %(status)s) "
                "AND (%(since)s::timestamptz IS NULL OR t.started_at >= %(since)s) "
                "AND (strpos(lower(concat_ws(' ', t.id, t.project, t.name, users.email)), lower(%(search)s)) > 0 "
                "OR strpos(lower((t.payload->'content'->'question')::text), lower(%(json_search)s)) > 0) "
                "ORDER BY t.started_at DESC, t.id DESC LIMIT %(limit)s OFFSET %(offset)s",
                {
                    **viewer,
                    "status": status,
                    "since": since,
                    "search": search,
                    # Stored questions are JSON strings, so search for the escaped form.
                    "json_search": json.dumps(search)[1:-1],
                    "limit": limit,
                    "offset": offset,
                },
            ).fetchall()
        for row in rows:
            attempt = row.pop("attempt") or {}
            row.update({key: attempt.get(key) for key in ("model", "ttft_ms", "input_tokens", "output_tokens")})
            row["question"] = row["question"] and row["question"][:300]
        return rows

    def application_trace(self, identifier, viewer):
        """Return None for another user's trace, exactly as if it did not exist."""
        with self.connect() as db:
            row = db.execute(
                "SELECT payload FROM application_traces WHERE id = %(trace)s AND (%(admin)s OR user_id = %(id)s)",
                {**viewer, "trace": identifier},
            ).fetchone()
        return row["payload"] if row else None

    def register_benchmark(self, data, validated=False):
        if not validated:
            validate(data, require_cases=False)
        identifier = fingerprint(data)
        splits = [case["split"] for case in data["cases"]]
        with self.connect() as db:
            db.execute(
                "INSERT INTO benchmarks (id, name, documents, dev_cases, test_cases, payload) "
                "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (
                    identifier,
                    data["name"],
                    len(data["documents"]),
                    splits.count("dev"),
                    splits.count("test"),
                    Json(data),
                ),
            )
        return identifier

    def benchmarks(self):
        with self.connect() as db:
            return db.execute(
                "SELECT id, name, documents, dev_cases + test_cases AS cases, "
                "json_build_object('dev', dev_cases, 'test', test_cases) AS splits "
                "FROM benchmarks ORDER BY created_at DESC"
            ).fetchall()

    def benchmark(self, identifier):
        benchmark = self._payload("benchmarks", identifier)
        if not benchmark:
            raise NotFoundError("Benchmark not found")
        return benchmark

    def enqueue(self, request, max_pending=MAX_PENDING_JOBS):
        with self.connect() as db:
            job = db.execute(
                "INSERT INTO jobs (id, total, request) SELECT %s, %s, %s "
                "WHERE (SELECT count(*) FROM jobs WHERE status IN ('QUEUED', 'RUNNING')) < %s "
                f"RETURNING {JOB}",
                (uuid.uuid4().hex, request.get("total", 0), Json(request), max_pending),
            ).fetchone()
        if not job:
            raise QueueFullError("Job queue is full. Wait for a job to finish.")
        return job

    def jobs(self, limit=30):
        with self.connect() as db:
            return db.execute(f"SELECT {JOB} FROM jobs ORDER BY created_at DESC LIMIT %s", (limit,)).fetchall()

    def job(self, identifier):
        with self.connect() as db:
            job = db.execute(f"SELECT {JOB} FROM jobs WHERE id = %s", (identifier,)).fetchone()
        if not job:
            raise NotFoundError("Job not found")
        return job

    def cancel_job(self, identifier):
        """Cancel a job; a running one stops at its next progress update."""
        with self.connect() as db:
            job = db.execute(
                "UPDATE jobs SET status = 'CANCELLED' "
                f"WHERE id = %s AND status IN ('QUEUED', 'RUNNING') RETURNING {JOB}",
                (identifier,),
            ).fetchone()
            db.execute(RELEASE_DOCUMENTS)
        if not job:
            raise ConflictError(f"This job is already {self.job(identifier)['status'].lower()}")
        return job

    def retry_job(self, identifier):
        with self.connect() as db:
            job = db.execute(
                "UPDATE jobs SET status = 'QUEUED', attempts = 0, progress = 0, error = NULL "
                f"WHERE id = %s AND status IN ('FAILED', 'CANCELLED') RETURNING {JOB}",
                (identifier,),
            ).fetchone()
            db.execute(
                "UPDATE documents SET status = 'QUEUED', error = NULL WHERE job_id = %s AND status = 'FAILED'",
                (identifier,),
            )
        if not job:
            raise ConflictError(f"This job is {self.job(identifier)['status'].lower()}; retry failed or cancelled jobs")
        return job

    def claim_job(self):
        with self.connect() as db:
            return db.execute(
                "UPDATE jobs SET status = 'RUNNING', attempts = attempts + 1 WHERE id = "
                "(SELECT id FROM jobs WHERE status = 'QUEUED' ORDER BY created_at LIMIT 1 FOR UPDATE SKIP LOCKED) "
                "RETURNING id, request"
            ).fetchone()

    def report_progress(self, identifier, done, total):
        with self.connect() as db:
            updated = db.execute(
                "UPDATE jobs SET progress = %s, total = %s WHERE id = %s AND status = 'RUNNING'",
                (done, total, identifier),
            )
            if not updated.rowcount:
                raise JobCancelledError("Cancelled")

    def finish_job(self, identifier, status, run_id=None, gates=None, error=None):
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET status = %s, run_id = %s, gates = %s, error = %s WHERE id = %s AND status = 'RUNNING'",
                (status, run_id, Json(gates) if gates else None, error, identifier),
            )

    def recover_jobs(self):
        """Requeue jobs a stopped worker left running, unless they keep stopping it."""
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET progress = 0, status = CASE WHEN attempts < %s THEN 'QUEUED' ELSE 'FAILED' END, "
                "error = CASE WHEN attempts < %s THEN NULL ELSE 'The worker stopped repeatedly during this job' END "
                "WHERE status = 'RUNNING'",
                (MAX_JOB_ATTEMPTS, MAX_JOB_ATTEMPTS),
            )
            db.execute(RELEASE_DOCUMENTS)
