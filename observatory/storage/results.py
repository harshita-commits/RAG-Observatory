"""Experiment runs, traces, benchmarks and the job queue."""

import json
import uuid

from psycopg.types.json import Json, Jsonb

from ..application_traces import validate_application_trace
from ..errors import ConflictError, JobCancelledError, NotFoundError, QueueFullError
from ..evaluation.benchmark import fingerprint, validate
from ..evaluation.signals import trace_signals
from ..limits import MAX_JOB_ATTEMPTS, MAX_PENDING_JOBS

JOB = "id, status, created_at, progress, total, run_id, gates, error"
# A document waiting for a job that will not finish must accept a new upload.
RELEASE_DOCUMENTS = """
UPDATE documents SET status = 'FAILED', error = 'Ingestion was cancelled or interrupted; retry its job or upload again'
FROM jobs WHERE jobs.id = documents.job_id AND jobs.status IN ('FAILED', 'CANCELLED')
AND documents.status IN ('QUEUED', 'PROCESSING')
"""
# Every read of several application traces goes through this, so the privacy rule lives in one place.
VISIBLE_TRACES = """
FROM application_traces t LEFT JOIN users ON users.id = t.user_id
LEFT JOIN LATERAL jsonb_to_record(t.signals) AS s(
    model TEXT, ttft_ms FLOAT, tokens_per_second FLOAT, input_tokens BIGINT, output_tokens BIGINT, search_ms FLOAT,
    answer_ms FLOAT, cut_off BOOLEAN, error_type TEXT, unknown BOOLEAN, uncited BOOLEAN, match_score FLOAT
) ON true
WHERE (%(admin)s OR t.user_id = %(id)s) AND (%(since)s::timestamptz IS NULL OR t.started_at >= %(since)s)
"""


def _percentile(share, value):
    # Failed requests stop early, so they would make the service look faster than it is.
    return f"percentile_cont({share}) WITHIN GROUP (ORDER BY {value}) FILTER (WHERE t.status = 'OK')"


TRACE_STATISTICS = f"""
count(*) AS requests,
count(*) FILTER (WHERE t.status = 'ERROR') AS errors,
{_percentile(0.5, "t.duration_ms")} AS duration_p50_ms,
{_percentile(0.95, "t.duration_ms")} AS duration_p95_ms,
{_percentile(0.5, "s.ttft_ms")} AS ttft_p50_ms,
{_percentile(0.95, "s.ttft_ms")} AS ttft_p95_ms,
count(s.ttft_ms) FILTER (WHERE t.status = 'OK') AS ttft_requests,
{_percentile(0.5, "s.search_ms")} AS search_p50_ms,
{_percentile(0.5, "s.answer_ms")} AS answer_p50_ms,
{_percentile(0.5, "s.tokens_per_second")} AS tokens_per_second,
{_percentile(0.5, "s.match_score")} AS match_score,
coalesce(sum(s.input_tokens), 0) AS input_tokens,
coalesce(sum(s.output_tokens), 0) AS output_tokens,
count(coalesce(s.input_tokens, s.output_tokens)) AS token_requests,
count(s.cut_off) AS finished,
count(*) FILTER (WHERE s.cut_off) AS cut_off,
count(s.unknown) AS answers,
count(*) FILTER (WHERE s.unknown) AS unknown,
count(*) FILTER (WHERE s.uncited) AS uncited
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
                "INSERT INTO application_traces "
                "(id, project, name, started_at, duration_ms, status, payload, user_id, signals) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (*summary, Json(trace), user_id, Jsonb(trace_signals(trace))),
            )

    def add_missing_signals(self):
        """Derive signals for traces saved before signals existed."""
        with self.connect() as db:
            rows = db.execute("SELECT id, payload FROM application_traces WHERE signals IS NULL").fetchall()
            db.cursor().executemany(
                "UPDATE application_traces SET signals = %s WHERE id = %s",
                [(Jsonb(trace_signals(row["payload"])), row["id"]) for row in rows],
            )

    def application_traces(
        self, viewer, limit=100, offset=0, search="", status=None, since=None, signal=None, project=None, model=None
    ):
        """Summaries of the traces this user may see: their own, or everyone's for an admin."""
        with self.connect() as db:
            rows = db.execute(
                "SELECT t.id, t.project, t.name, t.started_at, t.duration_ms, t.status, users.email AS user, "
                "t.payload->'content'->'question' AS question, s.model, s.ttft_ms, s.input_tokens, s.output_tokens "
                f"{VISIBLE_TRACES}"
                "AND (%(status)s::text IS NULL OR t.status = %(status)s) "
                "AND (%(signal)s::text IS NULL OR (t.signals->>%(signal)s)::boolean) "
                "AND (%(project)s::text IS NULL OR t.project = %(project)s) "
                "AND (%(model)s::text IS NULL OR s.model = %(model)s) "
                "AND (strpos(lower(concat_ws(' ', t.id, t.project, t.name, users.email)), lower(%(search)s)) > 0 "
                "OR strpos(lower((t.payload->'content'->'question')::text), lower(%(json_search)s)) > 0) "
                "ORDER BY t.started_at DESC, t.id DESC LIMIT %(limit)s OFFSET %(offset)s",
                {
                    **viewer,
                    "status": status,
                    "since": since,
                    "signal": signal,
                    "project": project,
                    "model": model,
                    "search": search,
                    # Stored questions are JSON strings, so search for the escaped form.
                    "json_search": json.dumps(search)[1:-1],
                    "limit": limit,
                    "offset": offset,
                },
            ).fetchall()
        for row in rows:
            row["question"] = row["question"] and row["question"][:300]
        return rows

    def trace_metrics(self, viewer, days, utc_offset):
        """Statistics over the traces this user may see, for whole local days including today."""
        # An offset in minutes, because PostgreSQL does not know every time zone name browsers send.
        zone = "AT TIME ZONE make_interval(mins => %(utc_offset)s)"
        groups = {
            "days": f"to_char(t.started_at {zone}, 'YYYY-MM-DD')",
            "projects": "t.project",
            "models": "s.model",
            "error_types": "s.error_type",
        }
        if viewer["admin"]:
            groups["users"] = "coalesce(users.email, 'Removed user')"
        with self.connect() as db:
            period = db.execute(
                f"SELECT to_char(day, 'YYYY-MM-DD') AS first_day, day {zone} AS since FROM "
                f"(SELECT date_trunc('day', now() {zone}) - make_interval(days => %(days)s) AS day) d",
                {"utc_offset": utc_offset, "days": days - 1},
            ).fetchone()
            values = {**viewer, "since": period["since"], "utc_offset": utc_offset}
            total = db.execute(f"SELECT {TRACE_STATISTICS} {VISIBLE_TRACES}", values).fetchone()
            grouped = {
                name: db.execute(
                    f"SELECT {key} AS key, {TRACE_STATISTICS} {VISIBLE_TRACES} AND {key} IS NOT NULL "
                    "GROUP BY 1 ORDER BY requests DESC, key",
                    values,
                ).fetchall()
                for name, key in groups.items()
            }
        return {**period, "total": total, "users": None, **grouped}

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
