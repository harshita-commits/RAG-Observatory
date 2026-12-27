import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from ..application_traces import validate_application_trace
from ..errors import NotFoundError, QueueFullError
from ..evaluation.benchmark import fingerprint, validate
from ..limits import MAX_PENDING_JOBS

ROOT = Path(__file__).resolve().parents[2]


class Store:
    def __init__(self, path=None):
        self.path = Path(path or ROOT / "artifacts" / "observatory.sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, created_at TEXT, payload TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS traces (id TEXT PRIMARY KEY, run_id TEXT, payload TEXT)")
            db.execute("CREATE INDEX IF NOT EXISTS traces_run ON traces(run_id)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS benchmarks (id TEXT PRIMARY KEY, name TEXT, created_at TEXT, payload TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, status TEXT, created_at TEXT, payload TEXT)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, created_at)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS application_traces (id TEXT PRIMARY KEY, started_at TEXT, payload TEXT)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS application_traces_started ON application_traces(started_at DESC)")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(self, run, traces):
        # A failed batch cannot leave a partial experiment in the dashboard.
        with self.connect() as db:
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?)", (run["id"], run["created_at"], json.dumps(run, allow_nan=False))
            )
            db.executemany(
                "INSERT INTO traces VALUES (?, ?, ?)",
                [(t["trace_id"], run["id"], json.dumps(t, allow_nan=False)) for t in traces],
            )

    def runs(self, limit=100, offset=0):
        with self.connect() as db:
            return [
                json.loads(row[0])
                for row in db.execute(
                    "SELECT payload FROM runs ORDER BY created_at DESC LIMIT ? OFFSET ?", (limit, offset)
                )
            ]

    def run(self, run_id):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM runs WHERE id=?", (run_id,)).fetchone()
            if not row:
                raise NotFoundError("Run not found")
            return json.loads(row[0])

    def traces(self, run_id, limit=None, offset=0):
        with self.connect() as db:
            return [
                json.loads(row[0])
                for row in db.execute(
                    "SELECT payload FROM traces WHERE run_id=? ORDER BY rowid LIMIT ? OFFSET ?",
                    (run_id, -1 if limit is None else limit, offset),
                )
            ]

    def trace(self, trace_id):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM traces WHERE id=?", (trace_id,)).fetchone()
            return json.loads(row[0]) if row else None

    def save_application_trace(self, trace):
        validate_application_trace(trace)
        with self.connect() as db:
            db.execute(
                "INSERT INTO application_traces VALUES (?, ?, ?)",
                (trace["id"], trace["started_at"], json.dumps(trace, allow_nan=False)),
            )

    def application_traces(self, limit=100, offset=0):
        with self.connect() as db:
            rows = db.execute(
                "SELECT id, json_extract(payload, '$.project'), json_extract(payload, '$.name'), "
                "started_at, json_extract(payload, '$.duration_ms'), json_extract(payload, '$.status') "
                "FROM application_traces ORDER BY started_at DESC, id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [
            {
                "id": trace_id,
                "project": project,
                "name": name,
                "started_at": started_at,
                "duration_ms": duration_ms,
                "status": status,
            }
            for trace_id, project, name, started_at, duration_ms, status in rows
        ]

    def application_trace(self, identifier):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM application_traces WHERE id=?", (identifier,)).fetchone()
            return json.loads(row[0]) if row else None

    def register_benchmark(self, data, validated=False):
        if not validated:
            validate(data, require_cases=False)
        identifier = fingerprint(data)
        with self.connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO benchmarks VALUES (?, ?, ?, ?)",
                (identifier, data["name"], datetime.now(timezone.utc).isoformat(), json.dumps(data, allow_nan=False)),
            )
        return identifier

    def benchmarks(self):
        with self.connect() as db:
            rows = db.execute(
                "SELECT id, name, json_array_length(payload, '$.documents'), json_array_length(payload, '$.cases'), "
                "(SELECT COUNT(*) FROM json_each(payload, '$.cases') WHERE json_extract(value, '$.split') = 'dev'), "
                "(SELECT COUNT(*) FROM json_each(payload, '$.cases') WHERE json_extract(value, '$.split') = 'test') "
                "FROM benchmarks ORDER BY created_at DESC"
            ).fetchall()
        return [
            {
                "id": identifier,
                "name": name,
                "documents": documents,
                "cases": cases,
                "splits": {"dev": dev_count, "test": test_count},
            }
            for identifier, name, documents, cases, dev_count, test_count in rows
        ]

    def benchmark(self, identifier):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM benchmarks WHERE id=?", (identifier,)).fetchone()
            if not row:
                raise NotFoundError("Benchmark not found")
            return json.loads(row[0])

    def enqueue(self, payload, max_pending=MAX_PENDING_JOBS):
        job = {
            "id": uuid.uuid4().hex,
            "status": "QUEUED",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "progress": 0,
            "total": payload.get("total", 0),
            "request": payload,
            "run_id": None,
            "error": None,
        }
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            count = db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('QUEUED','RUNNING')").fetchone()[0]
            if count >= max_pending:
                raise QueueFullError("Job queue is full. Wait for an experiment to finish.")
            db.execute(
                "INSERT INTO jobs VALUES (?, ?, ?, ?)",
                (job["id"], job["status"], job["created_at"], json.dumps(job, allow_nan=False)),
            )
        return self.public_job(job)

    def claim_job(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT payload FROM jobs WHERE status='QUEUED' ORDER BY created_at LIMIT 1").fetchone()
            if not row:
                return None
            job = json.loads(row[0])
            job["status"] = "RUNNING"
            db.execute("UPDATE jobs SET status=?, payload=? WHERE id=?", (job["status"], json.dumps(job), job["id"]))
            return job

    def update_job(self, identifier, **updates):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM jobs WHERE id=?", (identifier,)).fetchone()
            if not row:
                raise NotFoundError("Job not found")
            job = {**json.loads(row[0]), **updates}
            db.execute("UPDATE jobs SET status=?, payload=? WHERE id=?", (job["status"], json.dumps(job), identifier))
        return self.public_job(job)

    @staticmethod
    def public_job(job):
        return {k: v for k, v in job.items() if k != "request"}

    def jobs(self, limit=30):
        with self.connect() as db:
            return [
                self.public_job(json.loads(r[0]))
                for r in db.execute("SELECT payload FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))
            ]

    def job(self, identifier):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM jobs WHERE id=?", (identifier,)).fetchone()
        if not row:
            raise NotFoundError("Job not found")
        return self.public_job(json.loads(row[0]))

    def recover_jobs(self):
        with self.connect() as db:
            for identifier, payload in db.execute("SELECT id, payload FROM jobs WHERE status='RUNNING'").fetchall():
                job = {
                    **json.loads(payload),
                    "status": "INTERRUPTED",
                    "error": "Server stopped during this job. Submit it again; partial jobs are not automatically replayed.",
                }
                db.execute(
                    "UPDATE jobs SET status=?, payload=? WHERE id=?", (job["status"], json.dumps(job), identifier)
                )
