"""Background worker: runs queued jobs one at a time in its own process."""

import threading

from ..errors import JobCancelledError
from ..evaluation.experiment import run_experiment
from ..evaluation.external import evaluate_external
from ..services.ingestion import ingest_document


class Worker:
    def __init__(self, store, documents):
        self.store, self.documents = store, documents
        self.stop = threading.Event()

    def _run(self, request, progress):
        """Do the work and return the job fields it completes."""
        if request["kind"] == "ingestion":
            ingest_document(self.documents, request["document_id"], progress)
            return {"status": "COMPLETE"}
        run = self._evaluate(request, progress)
        return {"status": run["status"], "run_id": run["id"], "gates": run["gates"]}

    def _evaluate(self, request, progress):
        if request["kind"] == "experiment":
            return run_experiment(
                self.store,
                strategy=request["strategy"],
                top_k=request["top_k"],
                split=request["split"],
                mode=request["mode"],
                use_mlflow=request["mlflow"],
                use_ragas=request["ragas"],
                benchmark_data=self.store.benchmark(request["dataset_id"]),
                progress=progress,
                validated=True,
            )
        return evaluate_external(
            self.store,
            request["project"],
            request["records"],
            request["pipeline_config"],
            request["ragas"],
            request["mlflow"],
            progress,
            validated=True,
        )

    def process_one(self):
        job = self.store.claim_job()
        if not job:
            return False

        def progress(done, total):
            self.store.report_progress(job["id"], done, total)

        try:
            self.store.finish_job(job["id"], **self._run(job["request"], progress))
        except JobCancelledError:
            pass
        except Exception as exc:
            # Type only: provider exception messages may contain sensitive request text.
            message = (
                f"{type(exc).__name__}: worker failed; check server configuration. "
                "No secret-bearing error text is exported."
            )
            self.store.finish_job(job["id"], "FAILED", error=message)
        return True

    def run(self):
        """Process jobs until stopped. Any other worker waits here until this one exits."""
        with self.store.connect() as lock:
            lock.autocommit = True
            # PostgreSQL releases this lock when the process dies, so a job found running has no owner.
            lock.execute("SELECT pg_advisory_lock(hashtext(current_schema() || '.worker'))")
            self.store.recover_jobs()
            while not self.stop.is_set():
                # Fails if the connection holding the lock was lost; restarting then recovers safely.
                lock.execute("SELECT 1")
                if not self.process_one():
                    self.stop.wait(0.5)
