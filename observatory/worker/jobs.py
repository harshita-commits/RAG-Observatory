"""One bounded, durable local job queue. It is not a distributed task broker."""

import threading

from ..evaluation.experiment import run_experiment
from ..evaluation.external import evaluate_external
from ..services.ingestion import ingest_document
from ..services.submissions import prepare_experiment, prepare_external, prepare_predictions


class Jobs:
    def __init__(self, store, documents=None):
        self.store, self.documents = store, documents
        self.stop = threading.Event()
        self.thread = None

    def start(self):
        self.store.recover_jobs()
        self.thread = threading.Thread(target=self.work, daemon=True, name="observatory-worker")
        self.thread.start()

    def submit_experiment(self, request):
        return self.store.enqueue(prepare_experiment(self.store, request))

    def submit_external(self, request):
        return self.store.enqueue(prepare_external(request))

    def submit_predictions(self, request):
        return self.store.enqueue(prepare_predictions(self.store, request))

    def submit_ingestion(self, document_id):
        return self.store.enqueue({"kind": "ingestion", "document_id": document_id, "total": 1})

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
            self.store.update_job(job["id"], progress=done, total=total)

        try:
            self.store.update_job(job["id"], **self._run(job["request"], progress))
        except Exception as exc:
            # Type only: provider exception messages may contain sensitive request text.
            message = (
                f"{type(exc).__name__}: worker failed; check server configuration. "
                "No secret-bearing error text is exported."
            )
            self.store.update_job(job["id"], status="FAILED", error=message)
        return True

    def work(self):
        while not self.stop.is_set():
            if not self.process_one():
                self.stop.wait(0.5)

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2)
