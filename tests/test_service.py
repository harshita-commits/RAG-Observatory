import base64
import io
import json
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from observatory.client import ObservatoryAPIError
from observatory.evaluation.benchmark import load
from observatory.evaluation.external import evaluate_external
from observatory.tracing import ApplicationTracer
from tests.support import ServerCase

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "benchmark.json"


class ServiceTests(ServerCase):
    def test_dashboard_job_flow_and_durable_progress(self):
        dataset = self.client.register_benchmark(load(EXAMPLE))
        job = self.client.run_experiment(dataset, top_k=1)
        self.assertEqual(job["status"], "QUEUED")
        self.assertTrue(self.jobs.process_one())
        done = self.client.job(job["id"])
        self.assertEqual(done["status"], "COMPLETE")
        self.assertEqual(done["progress"], 2)
        self.assertTrue(done["run_id"])
        self.assertEqual(self.client.run(done["run_id"])["id"], done["run_id"])
        self.assertEqual(len(self.store.traces(done["run_id"])), 2)
        self.assertNotIn("request", done)
        self.client.token = "stale-token"
        self.assertTrue(self.client.register_benchmark(load(EXAMPLE)))

    def test_background_worker_completes_without_blocking_api(self):
        self.jobs.start()
        dataset = self.client.register_benchmark(load(EXAMPLE))
        job = self.client.run_experiment(dataset, top_k=1)
        done = self.client.wait(job["id"], timeout=10, interval=0.05)
        self.assertEqual(done["status"], "COMPLETE")

    def test_upload_retains_location_and_requires_labels(self):
        result = self.client._request(
            "POST",
            "/api/v1/uploads",
            {
                "name": "CSV import",
                "files": [
                    {
                        "name": "policy.csv",
                        "content_base64": base64.b64encode(b"policy,days\nannual leave,24\n").decode(),
                    }
                ],
            },
        )
        benchmark = result["benchmark"]
        self.assertEqual(benchmark["documents"][0]["location"]["row"], 2)
        self.assertIn("days: 24", benchmark["documents"][0]["text"])
        with self.assertRaisesRegex(ValueError, "labeled"):
            self.client.run_experiment(result["id"], top_k=1)
        benchmark["cases"] = [
            {
                "id": "c1",
                "question": "How many days of annual leave?",
                "reference": "24 days",
                "split": "dev",
                "slice": "direct",
                "relevant_ids": [benchmark["documents"][0]["id"]],
            }
        ]
        new_id = self.client.register_benchmark(benchmark)
        self.assertNotEqual(new_id, result["id"])
        self.assertEqual(self.store.benchmark(result["id"])["cases"], [])

    def test_external_pipeline_evaluates_existing_predictions(self):
        questions = []

        def pipeline(question):
            questions.append(question)
            if "carryover" in question:
                return {
                    "response": "Five days. [leave-policy-1]",
                    "contexts": [{"id": "leave-policy-1", "text": "Carryover is limited to five days."}],
                }
            return {"response": "I do not know based on the available evidence.", "contexts": []}

        job = self.client.evaluate_pipeline("existing-rag-v1", load(EXAMPLE), pipeline, split="test")
        self.jobs.process_one()
        done = self.client.wait(job["id"])
        run = self.store.run(done["run_id"])
        self.assertEqual(run["config"]["mode"], "external")
        self.assertEqual(run["summary"]["recall_at_k"]["mean"], 1)
        self.assertIsNone(run["summary"]["generator_cost_usd"])
        self.assertIsNone(run["summary"]["input_tokens"])
        self.assertEqual(len(questions), 2)
        for trace in self.store.traces(run["id"]):
            self.assertEqual(trace["spans"][0]["name"], "evaluate.external")
            self.assertFalse(any(s["kind"] == "LLM" for s in trace["spans"]))
            self.assertIsNotNone(trace["source_latency_ms"])
            self.assertEqual(trace["request_id"], trace["trace_id"])
            self.assertIn("question", trace["content"])
            self.assertIn("answer", trace["content"])
            self.assertEqual(trace["request_metadata"]["source"], "external-predictions")

    def test_security_rejects_missing_token_and_foreign_origin(self):
        for headers in (
            {"Content-Type": "application/json"},
            {
                "Content-Type": "application/json",
                "Origin": "https://evil.example",
                "X-Observatory-Token": self.client.token,
            },
        ):
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(self.base + "/api/v1/datasets", b"{}", headers), timeout=5)
            self.assertEqual(error.exception.code, 403)
            error.exception.close()

    def test_prediction_api_joins_saved_labels_without_running_builtin_pipeline(self):
        from unittest.mock import patch

        dataset_id = self.client.register_benchmark(load(EXAMPLE))
        questions = self.client.questions(dataset_id)
        self.assertEqual(len(questions), 2)
        self.assertTrue(all(set(case) == {"id", "question"} for case in questions))
        predictions = [
            {
                "case_id": questions[0]["id"],
                "response": "Five days. [leave-policy-1]",
                "contexts": [{"id": "leave-policy-1", "text": "Carryover is limited to five days."}],
                "latency_ms": 42,
            },
            {"case_id": questions[1]["id"], "response": "I do not know.", "contexts": []},
        ]
        with patch("observatory.worker.jobs.run_experiment", side_effect=AssertionError("Must not run built-in RAG")):
            job = self.client.evaluate_predictions(
                "my-rag-corpus-v1", dataset_id, predictions, pipeline_config={"version": "baseline"}
            )
            self.assertEqual(job["status"], "QUEUED")
            self.jobs.process_one()
        done = self.client.wait(job["id"])
        self.assertEqual(done["status"], "COMPLETE")
        run = self.store.run(done["run_id"])
        self.assertEqual(run["config"]["mode"], "external")
        self.assertEqual(run["config"]["pipeline_config"], {"version": "baseline"})
        self.assertEqual(run["summary"]["recall_at_k"]["mean"], 1)
        traces = {trace["case_id"]: trace for trace in self.store.traces(run["id"])}
        self.assertEqual(traces[questions[0]["id"]]["source_latency_ms"], 42)
        self.assertEqual(traces[questions[0]["id"]]["reference"], load(EXAMPLE)["cases"][2]["reference"])
        self.assertIsNone(traces[questions[1]["id"]]["source_latency_ms"])
        candidate = self.client.evaluate_predictions(
            "my-rag-corpus-v1", dataset_id, predictions, pipeline_config={"version": "candidate"}
        )
        self.jobs.process_one()
        candidate_run = self.client.wait(candidate["id"])["run_id"]
        comparison = self.client._request("GET", f"/api/v1/compare?baseline={run['id']}&candidate={candidate_run}")
        self.assertEqual(comparison["paired_delta"]["mean"], 0)

    def test_prediction_api_rejects_incomplete_or_invalid_predictions(self):
        dataset_id = self.client.register_benchmark(load(EXAMPLE))
        valid = [
            {"case_id": "leave-test-1", "response": "Five days.", "contexts": []},
            {"case_id": "leave-test-2", "response": "I do not know.", "contexts": []},
        ]
        invalid = [
            ([], "between 1 and 500"),
            (valid[:1], "missing case_ids"),
            ([valid[0], valid[0]], "Duplicate case_id"),
            ([{**valid[0], "case_id": "leave-dev-1"}, valid[1]], "Unknown case_id"),
            ([{**valid[0], "reference": "overwrite labels"}, valid[1]], "labels come from"),
            ([{**valid[0], "contexts": "not a list"}, valid[1]], "contexts must"),
            ([{**valid[0], "latency_ms": -1}, valid[1]], "latency_ms"),
            ([{**valid[0], "response": ""}, valid[1]], "response"),
            (["invalid"], "must be an object"),
        ]
        for predictions, error in invalid:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.client.evaluate_predictions("my-rag", dataset_id, predictions)
        with self.assertRaisesRegex(ValueError, "split must"):
            self.client.questions(dataset_id, split="invalid")
        with self.assertRaisesRegex(ValueError, "split must"):
            self.client.evaluate_predictions("my-rag", dataset_id, valid, split="invalid")
        with self.assertRaisesRegex(ValueError, "project is required"):
            self.client.evaluate_predictions("", dataset_id, valid)
        with self.assertRaisesRegex(ValueError, "pipeline_config"):
            self.client._request(
                "POST",
                "/api/v1/predictions",
                {"project": "my-rag", "dataset_id": dataset_id, "predictions": valid, "pipeline_config": []},
            )
        with self.assertRaises(ValueError):
            self.client.questions("missing-dataset")
        with self.assertRaises(ValueError):
            self.client.evaluate_predictions("my-rag", "missing-dataset", valid)
        unlabeled = load(EXAMPLE)
        unlabeled["cases"] = []
        with self.assertRaisesRegex(ValueError, "labeled"):
            self.client.questions(self.client.register_benchmark(unlabeled))
        self.assertEqual(self.store.jobs(), [])

    def test_prediction_api_requires_session_token(self):
        with self.assertRaises(HTTPError) as error:
            urlopen(Request(self.base + "/api/v1/predictions", b"{}", {"Content-Type": "application/json"}), timeout=5)
        self.assertEqual(error.exception.code, 403)
        error.exception.close()

    def test_only_versioned_api_is_documented_and_served(self):
        paths = self.client._request("GET", "/openapi.json")["paths"]
        self.assertIn("/api/v1/experiments", paths)
        self.assertTrue(all(path.startswith("/api/v1/") for path in paths))
        self.assertEqual(self.request_error("/api/datasets", b"{}")[0], 405)
        self.assertEqual(self.request_error("/api/datasets")[0], 404)

    def test_malformed_requests_name_each_field(self):
        status, body = self.request_error("/api/v1/experiments", b'{"top_k": "3", "strategy": "x"}')
        self.assertEqual(status, 400)
        self.assertEqual({d["field"] for d in body["details"]}, {"dataset_id", "top_k", "strategy"})
        self.assertIn("dataset_id is required", body["error"])

    def test_registration_preserves_content_hash_and_metadata(self):
        from observatory.evaluation.benchmark import fingerprint

        benchmark = load(EXAMPLE)
        benchmark["owner"] = {"team": "hr"}
        benchmark["documents"][0]["page"] = 4
        self.assertEqual(self.client.register_benchmark(benchmark), fingerprint(benchmark))

    def test_requests_are_refused_by_host_size_and_unstorable_numbers(self):
        self.assertEqual(self.request_error("/api/v1/runs", Host="evil.example")[0], 403)
        self.assertEqual(self.request_error("/api/v1/application-traces", b" " * (256 * 1024 + 1))[0], 413)
        record = {
            "case_id": "a",
            "question": "q",
            "response": "r",
            "reference": "r",
            "slice": "direct",
            "relevant_ids": ["d"],
            "contexts": [{"id": "d", "text": "t", "score": float("nan")}],
        }
        body = json.dumps({"project": "p", "records": [record]}).encode()
        self.assertEqual(self.request_error("/api/v1/evaluations", body)[0], 400)
        self.assertEqual(self.store.jobs(), [])

    def test_corrupt_upload_and_internal_errors_hide_details(self):
        from unittest.mock import patch

        corrupt = {"files": [{"name": "a.docx", "content_base64": base64.b64encode(b"private").decode()}]}
        self.assertEqual(
            self.request_error("/api/v1/uploads", json.dumps(corrupt).encode()),
            (400, {"error": "BadZipFile: file could not be processed"}),
        )
        with patch.object(self.store, "runs", side_effect=RuntimeError("private")):
            self.assertEqual(self.request_error("/api/v1/runs"), (500, {"error": "Internal server error"}))

    def test_invalid_config_and_pagination(self):
        identifier = self.client.register_benchmark(load(EXAMPLE))
        with self.assertRaisesRegex(ValueError, "top_k"):
            self.client.run_experiment(identifier, top_k=999)
        with self.assertRaises(ValueError):
            self.client._request("GET", "/api/v1/runs?limit=10000")
        self.assertEqual(self.client._request("GET", "/api/v1/runs?limit=1&offset=0"), [])

    def test_comparison_requires_an_answerable_case(self):
        from observatory.evaluation.experiment import compare

        records = [
            {
                "case_id": "unknown",
                "question": "What is unavailable?",
                "response": "I do not know.",
                "reference": "I do not know.",
                "relevant_ids": [],
                "contexts": [],
                "slice": "unanswerable",
            }
        ]
        run = evaluate_external(self.store, "unknown-corpus", records)
        with self.assertRaisesRegex(ValueError, "answerable question"):
            compare(self.store, run["id"], run["id"])

    def test_queue_backpressure_and_restart_recovery(self):
        for i in range(8):
            self.store.enqueue({"total": i})
        with self.assertRaises(OverflowError):
            self.store.enqueue({})
        claimed = self.store.claim_job()
        self.assertEqual(claimed["status"], "RUNNING")
        self.store.recover_jobs()
        self.assertEqual(self.store.job(claimed["id"])["status"], "INTERRUPTED")
        self.assertEqual(sum(j["status"] == "QUEUED" for j in self.store.jobs()), 7)

    def test_application_trace_without_benchmark_and_content_is_opt_in(self):
        tracer = ApplicationTracer("example", self.base)
        try:
            with tracer.trace("answer") as trace:
                with trace.span("retrieval") as span:
                    span.record_count(2)
                    span.record_attribute("retriever", "bm25")
                    span.record_metric("query_characters", 42)
                    span.record_content("context", "private context")
                    with trace.span("nested"):
                        pass
                with trace.span("generation") as span:
                    span.record_content("answer", "private answer")
            self.assertTrue(tracer.flush())
            self.assertEqual(tracer.delivery_stats, {"pending": 0, "dropped": 0, "failed": 0})
            saved = self.store.application_trace(trace.id)
            self.assertEqual(self.store.runs(), [])
            self.assertEqual([s["name"] for s in saved["spans"]], ["retrieval", "nested", "generation"])
            self.assertEqual(saved["spans"][1]["parent_id"], saved["spans"][0]["id"])
            self.assertEqual(saved["spans"][0]["count"], 2)
            self.assertEqual(saved["spans"][0]["attributes"]["retriever"], "bm25")
            self.assertEqual(saved["spans"][0]["metrics"]["query_characters"], 42)
            self.assertNotIn("private", json.dumps(saved))
            self.assertEqual(self.client._request("GET", "/api/v1/application-traces")[0]["id"], trace.id)
            self.assertEqual(self.client._request("GET", "/api/v1/application-traces/" + trace.id), saved)
        finally:
            tracer.close()

        tracer = ApplicationTracer("example", self.base, capture_content=True)
        try:
            with tracer.trace("answer") as captured:
                captured.record_content("question", "approved question")
                captured.record_content("prompt", "approved prompt")
                captured.record_content("answer", "approved answer")
                captured.record_attribute("session_id", "session-123")
                captured.record_attribute("correlation_id", "correlation-456")
                with captured.span("retrieval") as span:
                    span.record_content("context", "approved context")
            self.assertTrue(tracer.flush())
            saved = self.store.application_trace(captured.id)
            self.assertEqual(saved["content"]["question"], "approved question")
            self.assertEqual(saved["content"]["prompt"], "approved prompt")
            self.assertEqual(saved["content"]["answer"], "approved answer")
            self.assertEqual(saved["session_id"], "session-123")
            self.assertEqual(saved["correlation_id"], "correlation-456")
            self.assertEqual(saved["spans"][0]["content"]["context"], "approved context")
        finally:
            tracer.close()

    def test_application_trace_records_candidates_and_model_attempts(self):
        def capture(capture_content):
            tracer = ApplicationTracer("example", self.base, capture_content=capture_content)
            try:
                with tracer.trace("answer") as trace:
                    trace.record_candidates(
                        [
                            {"chunk_id": "c1", "score": -0.5, "source": "private.pdf", "text": "private\n\nparagraphs"},
                            {"chunk_id": "c2"},
                        ]
                    )
                    trace.record_model_attempt("m", status="ERROR", provider="ollama")
                    trace.record_model_attempt("m", input_tokens=7, output_tokens=None, finish_reason="stop")
                    with self.assertRaises(ValueError):
                        trace.record_model_attempt("m", api_key="x")
                    with self.assertRaises(ValueError):
                        trace.record_candidates([{"chunk_id": "c1", "score": float("nan")}])
                    with self.assertRaises(ValueError):
                        trace.record_attribute("bad_float", float("inf"))
                self.assertTrue(tracer.flush())
                self.assertEqual(tracer.delivery_stats["failed"], 0)
                return self.store.application_trace(trace.id)
            finally:
                tracer.close()

        saved = capture(True)
        self.assertEqual([c["rank"] for c in saved["retrieval_candidates"]], [1, 2])
        self.assertEqual(saved["retrieval_candidates"][0]["text"], "private\n\nparagraphs")
        self.assertEqual([(a["attempt"], a["status"]) for a in saved["model_attempts"]], [(1, "ERROR"), (2, "OK")])
        self.assertEqual(saved["model_attempts"][1]["input_tokens"], 7)
        redacted = capture(False)
        self.assertEqual(redacted["retrieval_candidates"][0]["score"], -0.5)
        self.assertNotIn("private", json.dumps(redacted))

    def test_application_trace_records_error_without_changing_exception(self):
        tracer = ApplicationTracer("example", self.base)
        try:
            with self.assertRaisesRegex(RuntimeError, "private failure"):
                with tracer.trace("answer") as trace:
                    with trace.span("generation"):
                        raise RuntimeError("private failure")
            self.assertTrue(tracer.flush())
            saved = self.store.application_trace(trace.id)
            self.assertEqual(saved["status"], "ERROR")
            self.assertEqual(saved["spans"][0]["error_type"], "RuntimeError")
            self.assertNotIn("private failure", json.dumps(saved))
        finally:
            tracer.close()

    def test_application_trace_collector_rejects_bad_requests(self):
        with self.assertRaises(HTTPError) as error:
            urlopen(
                Request(self.base + "/api/v1/application-traces", b"{}", {"Content-Type": "application/json"}),
                timeout=5,
            )
        self.assertEqual(error.exception.code, 403)
        error.exception.close()
        with self.assertRaises(ValueError):
            self.client._request("POST", "/api/v1/application-traces", {"question": "not a trace"})
        with self.assertRaises(ObservatoryAPIError) as bad_get:
            self.client._request("GET", "/api/v1/application-traces/" + "a" * 32)
        self.assertEqual(bad_get.exception.status, 404)
        self.assertEqual(self.store.application_traces(), [])

    def test_application_trace_delivery_failure_does_not_break_application(self):
        from unittest.mock import patch
        from urllib.error import URLError

        tracer = ApplicationTracer("example", self.base)
        try:
            with patch.object(tracer, "_send", side_effect=URLError("private detail")):
                with self.assertLogs("observatory.tracing", level="WARNING") as logs:
                    with tracer.trace("answer") as trace:
                        with trace.span("generation"):
                            answer = "application result"
                    self.assertTrue(tracer.flush())
            self.assertEqual(answer, "application result")
            self.assertEqual(tracer.delivery_stats["failed"], 1)
            self.assertNotIn("private detail", str(logs.output))
        finally:
            tracer.close()

    def test_application_trace_refreshes_stale_token_and_truncates(self):
        tracer = ApplicationTracer("example", self.base)
        tracer._token = "stale"
        try:
            with self.assertLogs("observatory.tracing", level="WARNING"):
                with tracer.trace("answer") as trace:
                    for _ in range(101):
                        with trace.span("retrieval") as span:
                            span.record_count(1)
            self.assertTrue(tracer.flush())
            self.assertEqual(tracer.delivery_stats["failed"], 0)
            saved = self.store.application_trace(trace.id)
            self.assertTrue(saved["truncated"])
            self.assertEqual(len(saved["spans"]), 100)
        finally:
            tracer.close()

    def test_trace_example_delivers_without_experiment(self):
        import sys
        from contextlib import redirect_stdout
        from unittest.mock import patch

        from examples.trace_application import main

        output = io.StringIO()
        with patch.object(sys, "argv", ["example", "--url", self.base]), redirect_stdout(output):
            main()
        self.assertIn("Trace delivered", output.getvalue())
        self.assertEqual(self.store.runs(), [])
        self.assertEqual(self.store.application_traces()[0]["project"], "example-app")

    def test_application_tracing_does_not_query_model_capabilities(self):
        from unittest.mock import patch

        tracer = ApplicationTracer("example", self.base)
        try:
            with patch("observatory.api.routes.capabilities", side_effect=AssertionError("unexpected provider probe")):
                with tracer.trace("answer"):
                    pass
                self.assertTrue(tracer.flush())
            self.assertEqual(tracer.delivery_stats["failed"], 0)
        finally:
            tracer.close()

    def test_application_tracing_drops_oversized_and_full_queue(self):
        from unittest.mock import patch

        started, release = threading.Event(), threading.Event()
        tracer = ApplicationTracer("example", self.base, capture_content=True, queue_size=1)

        def wait_for_release(_):
            started.set()
            release.wait(5)

        try:
            with self.assertLogs("observatory.tracing", level="WARNING") as logs:
                with tracer.trace("oversized") as trace:
                    for _ in range(14):
                        with trace.span("retrieval") as span:
                            span.record_content("context", "x" * 20000)
                with patch.object(tracer, "_send", side_effect=wait_for_release):
                    with tracer.trace("first"):
                        pass
                    self.assertTrue(started.wait(2))
                    with tracer.trace("second"):
                        pass
                    with tracer.trace("queue-full"):
                        pass
                    release.set()
                    self.assertTrue(tracer.flush())
            self.assertEqual(tracer.delivery_stats["dropped"], 2)
            self.assertIn("size limit", str(logs.output))
            self.assertIn("queue is full", str(logs.output))
        finally:
            release.set()
            tracer.close()

    def test_external_evaluation_flags_false_abstention(self):
        records = [
            {
                "case_id": "answerable-1",
                "question": "What is the annual leave entitlement?",
                "response": "I do not know based on the available evidence.",
                "reference": "24 days.",
                "relevant_ids": ["leave-policy-1"],
                "contexts": [{"id": "leave-policy-1", "text": "Annual leave is 24 days."}],
                "slice": "direct",
            }
        ]
        run = evaluate_external(self.store, "abstention-parity", records)
        trace = self.store.traces(run["id"])[0]
        self.assertIn("false_abstention", trace["flags"])


if __name__ == "__main__":
    unittest.main()
