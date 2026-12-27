"""Framework-independent local API client; standard library only."""

import json
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


class ObservatoryClient:
    def __init__(self, base_url="http://127.0.0.1:8000"):
        self.base_url = base_url.rstrip("/")
        self.token = self._request("GET", "/api/v1/session")["token"]

    def _open(self, method, path, body=None, content_type="application/json"):
        headers = {"Content-Type": content_type}
        if hasattr(self, "token"):
            headers["X-Observatory-Token"] = self.token
        try:
            return urlopen(Request(self.base_url + path, body, headers, method=method), timeout=600)
        except HTTPError as exc:
            try:
                message = json.load(exc).get("error", str(exc))
            except ValueError:
                message = str(exc)
            raise ValueError(message) from exc

    def _request(self, method, path, payload=None):
        body = json.dumps(payload, allow_nan=False).encode() if payload is not None else None
        with self._open(method, path, body) as response:
            return json.load(response)

    def create_collection(self, name):
        return self._request("POST", "/api/v1/collections", {"name": name})["id"]

    def documents(self, collection_id):
        return self._request("GET", f"/api/v1/collections/{collection_id}/documents")

    def upload_document(self, collection_id, path, vision=False):
        """Queue a file for document chat; pass the returned job_id to wait()."""
        path, boundary = Path(path), uuid.uuid4().hex
        name = path.name.replace('"', "%22")
        body = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="vision"\r\n\r\n{str(vision).lower()}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n\r\n'
        ).encode()
        body += path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        route = f"/api/v1/collections/{collection_id}/documents"
        with self._open("POST", route, body, f"multipart/form-data; boundary={boundary}") as response:
            return json.load(response)

    def ask(self, collection_id, question, history=(), top_k=5, on_text=lambda text: None):
        """Return {answer, sources, cited, trace_id}; on_text receives the answer as it is generated."""
        payload = json.dumps({"question": question, "history": list(history), "top_k": top_k}).encode()
        result = {"answer": ""}
        with self._open("POST", f"/api/v1/collections/{collection_id}/chat", payload) as response:
            for line in response:
                key, _, value = line.decode().partition(": ")
                if key == "event":
                    event = value.strip()
                elif key == "data":
                    data = json.loads(value)
                    if event == "error":
                        raise RuntimeError(data["error"])
                    if event == "token":
                        result["answer"] += data["text"]
                        on_text(data["text"])
                    else:
                        result.update({"sources": data} if event == "sources" else data)
        if "trace_id" not in result:
            raise RuntimeError("The answer ended early")
        return result

    def register_benchmark(self, benchmark):
        return self._request("POST", "/api/v1/datasets", benchmark)["id"]

    def run_experiment(
        self, dataset_id, strategy="bm25", top_k=3, split="dev", mode="offline", ragas=False, mlflow=False
    ):
        return self._request(
            "POST",
            "/api/v1/experiments",
            dict(
                dataset_id=dataset_id,
                strategy=strategy,
                top_k=top_k,
                split=split,
                mode=mode,
                ragas=ragas,
                mlflow=mlflow,
            ),
        )

    def evaluate(self, project, records, pipeline_config=None, ragas=False, mlflow=False):
        return self._request(
            "POST",
            "/api/v1/evaluations",
            dict(project=project, records=records, pipeline_config=pipeline_config or {}, ragas=ragas, mlflow=mlflow),
        )

    def job(self, job_id):
        return self._request("GET", "/api/v1/jobs/" + job_id)

    def questions(self, dataset_id, split="test"):
        """Return case IDs and questions only, without references or evidence labels."""
        return self._request(
            "GET", "/api/v1/datasets/" + quote(dataset_id, safe="") + "/questions?" + urlencode({"split": split})
        )["cases"]

    def evaluate_predictions(
        self, project, dataset_id, predictions, split="test", pipeline_config=None, ragas=False, mlflow=False
    ):
        """Submit {case_id, response, contexts, latency_ms?}; labels stay on the server."""
        return self._request(
            "POST",
            "/api/v1/predictions",
            dict(
                project=project,
                dataset_id=dataset_id,
                predictions=predictions,
                split=split,
                pipeline_config=pipeline_config or {},
                ragas=ragas,
                mlflow=mlflow,
            ),
        )

    def wait(self, job_id, timeout=300, interval=1):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.job(job_id)
            if job["status"] not in {"QUEUED", "RUNNING"}:
                return job
            time.sleep(interval)
        raise TimeoutError("Job is still pending; query it by ID later")

    def evaluate_pipeline(
        self, project, benchmark, pipeline, split="test", pipeline_config=None, ragas=False, mlflow=False
    ):
        """callback(question) -> {response: str, contexts: [{id, text, ...}]}.

        Only the question enters your callback. Gold labels stay with evaluation.
        This does not reconstruct the pipeline's original internal spans.
        """
        records = []
        for case in benchmark["cases"]:
            if case["split"] != split:
                continue
            start = time.perf_counter()
            prediction = pipeline(case["question"])
            elapsed = (time.perf_counter() - start) * 1000
            records.append(
                {
                    "case_id": case["id"],
                    "question": case["question"],
                    "slice": case["slice"],
                    "reference": case["reference"],
                    "relevant_ids": case["relevant_ids"],
                    "response": prediction["response"],
                    "contexts": prediction["contexts"],
                    "latency_ms": elapsed,
                }
            )
        return self.evaluate(project, records, pipeline_config, ragas, mlflow)
