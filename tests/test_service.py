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
from observatory.tracing import ApplicationTracer, TraceRecorder
from tests.support import EMAIL, PASSWORD, ServerCase

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "benchmark.json"


class ServiceTests(ServerCase):
    def test_dashboard_job_flow_and_durable_progress(self):
        dataset = self.client.register_benchmark(load(EXAMPLE))
        job = self.client.run_experiment(dataset, top_k=1)
        self.assertEqual(job["status"], "QUEUED")
        self.assertTrue(self.worker.process_one())
        done = self.client.job(job["id"])
        self.assertEqual(done["status"], "COMPLETE")
        self.assertEqual(done["progress"], 2)
        self.assertTrue(done["run_id"])
        self.assertEqual(self.client.run(done["run_id"])["id"], done["run_id"])
        self.assertEqual(len(self.store.traces(done["run_id"])), 2)
        self.assertNotIn("request", done)

    def test_background_worker_completes_without_blocking_api(self):
        worker = threading.Thread(target=self.worker.run)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(self.worker.stop.set)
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
        self.worker.process_one()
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

    def test_every_endpoint_needs_a_valid_key_and_its_own_origin(self):
        public = {("/api/v1/health", "get"), ("/api/v1/session", "post"), ("/api/v1/accounts", "post")}
        for path, methods in self.client._request("GET", "/openapi.json")["paths"].items():
            for method in methods:
                if (path, method) in public:
                    continue
                for headers in ({}, {"Authorization": "Bearer wrong"}):
                    request = Request(self.base + path, headers=headers, method=method.upper())
                    with self.subTest(path=path, method=method), self.assertRaises(HTTPError) as error:
                        urlopen(request, timeout=5)
                    self.assertEqual(error.exception.code, 401)
                    error.exception.close()
        self.assertEqual(self.request_error("/api/v1/datasets", b"{}", Origin="https://evil.example")[0], 403)

    def test_sign_up_and_duplicate_cannot_reset_existing_password(self):
        body = json.dumps({"email": " New@Example.com ", "password": PASSWORD}).encode()
        headers = {"Content-Type": "application/json"}
        with urlopen(Request(self.base + "/api/v1/accounts", body, headers)) as response:
            self.assertEqual(response.status, 201)
        login = json.dumps({"email": "new@example.com", "password": PASSWORD}).encode()
        with urlopen(Request(self.base + "/api/v1/session", login, headers)) as response:
            cookie = response.headers["Set-Cookie"].split(";")[0]
        with urlopen(Request(self.base + "/api/v1/session", headers={"Cookie": cookie})) as response:
            account = json.load(response)
            self.assertEqual(account["email"], "new@example.com")
            self.assertFalse(account["admin"])

        duplicate = json.dumps({"email": "NEW@example.com", "password": "another long password"}).encode()
        self.assertEqual(self.request_error("/api/v1/accounts", duplicate)[0], 409)
        self.assertIsNotNone(self.users.sign_in("new@example.com", PASSWORD))
        self.assertIsNone(self.users.sign_in("new@example.com", "another long password"))

    def test_sign_up_rejects_invalid_input_and_limits_attempts(self):
        for email, password in (("bad-email", PASSWORD), ("new@example.com", "short")):
            body = json.dumps({"email": email, "password": password}).encode()
            self.assertEqual(self.request_error("/api/v1/accounts", body)[0], 400)
        body = json.dumps({"email": "new@example.com", "password": PASSWORD}).encode()
        with urlopen(Request(self.base + "/api/v1/accounts", body, {"Content-Type": "application/json"})) as response:
            self.assertEqual(response.status, 201)
        for _ in range(7):
            self.assertEqual(self.request_error("/api/v1/accounts", body)[0], 409)
        self.assertEqual(self.request_error("/api/v1/accounts", body)[0], 429)

    def test_sign_in_sessions_and_key_revocation(self):
        body = json.dumps({"email": EMAIL.upper(), "password": PASSWORD}).encode()
        with urlopen(Request(self.base + "/api/v1/session", body, {"Content-Type": "application/json"})) as response:
            cookie = response.headers["Set-Cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=strict", cookie)
        signed_in = {"Cookie": cookie.split(";")[0]}
        with urlopen(Request(self.base + "/api/v1/session", headers=signed_in)) as response:
            self.assertEqual(json.load(response)["email"], EMAIL)
        with urlopen(Request(self.base + "/api/v1/session", headers=signed_in, method="DELETE")):
            pass
        with self.assertRaises(HTTPError) as error:
            urlopen(Request(self.base + "/api/v1/session", headers=signed_in))
        error.exception.close()
        with self.database.connect() as db:
            self.assertNotIn(self.api_key, str(db.execute("SELECT * FROM tokens").fetchall()))
        [key] = self.client._request("GET", "/api/v1/api-keys")
        self.client._request("DELETE", f"/api/v1/api-keys/{key['id']}")
        with self.assertRaises(ObservatoryAPIError) as revoked:
            self.client.runs()
        self.assertEqual(revoked.exception.status, 401)

    def test_password_guessing_is_limited_and_reset_ends_sessions(self):
        session = self.users.sign_in(EMAIL, PASSWORD)
        wrong = json.dumps({"email": EMAIL, "password": "wrong"}).encode()
        statuses = [self.request_error("/api/v1/session", wrong)[0] for _ in range(11)]
        self.assertEqual(statuses[0], 401)
        self.assertEqual(statuses[-1], 429)
        self.users.set_password(EMAIL, "a different passphrase")
        self.assertIsNone(self.users.authenticate(session))
        self.assertIsNone(self.users.sign_in(EMAIL, PASSWORD))
        with self.assertRaises(ValueError):
            self.users.set_password(EMAIL, "short")
        self.users.remove(EMAIL)
        self.assertIsNone(self.users.authenticate(self.api_key))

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
            self.worker.process_one()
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
        self.worker.process_one()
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

    def test_requests_are_refused_by_size_and_unstorable_numbers(self):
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
        claimed = self.store.claim_job()["id"]
        self.assertEqual(self.store.job(claimed)["status"], "RUNNING")
        for _ in range(2):
            self.store.recover_jobs()
            self.assertEqual(self.store.job(claimed)["status"], "QUEUED")
            self.assertEqual(self.store.claim_job()["id"], claimed)
        self.store.recover_jobs()
        self.assertEqual(self.store.job(claimed)["status"], "FAILED")

    def test_jobs_can_be_cancelled_while_running_and_retried(self):
        from unittest.mock import patch

        dataset = self.client.register_benchmark(load(EXAMPLE))
        job = self.client.run_experiment(dataset, top_k=1)["id"]
        report = self.store.report_progress

        def cancel_midway(*args):
            self.client.cancel_job(job)
            report(*args)

        with patch.object(self.store, "report_progress", side_effect=cancel_midway):
            self.worker.process_one()
        self.assertEqual(self.client.job(job)["status"], "CANCELLED")
        self.assertEqual(self.store.runs(), [])
        with self.assertRaisesRegex(ValueError, "already cancelled"):
            self.client.cancel_job(job)
        self.assertEqual(self.client.retry_job(job)["status"], "QUEUED")
        self.worker.process_one()
        self.assertEqual(self.client.job(job)["status"], "COMPLETE")
        with self.assertRaisesRegex(ValueError, "retry failed or cancelled"):
            self.client.retry_job(job)

    def test_only_one_worker_runs_at_a_time(self):
        with self.database.connect() as other:
            other.execute("SELECT pg_advisory_lock(hashtext(current_schema() || '.worker'))")
            worker = threading.Thread(target=self.worker.run)
            worker.start()
            self.addCleanup(self.worker.stop.set)
            self.store.enqueue({"kind": "ingestion", "document_id": "missing"})
            worker.join(1)
            self.assertEqual(self.store.jobs()[0]["status"], "QUEUED")
        for _ in range(100):
            if self.store.jobs()[0]["status"] == "FAILED":
                break
            worker.join(0.05)
        self.assertEqual(self.store.jobs()[0]["status"], "FAILED")
        self.worker.stop.set()
        worker.join()

    def test_application_trace_without_benchmark_and_content_is_opt_in(self):
        tracer = ApplicationTracer("example", self.base, api_key=self.api_key)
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
            saved = self.store.application_trace(trace.id, self.user)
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

        tracer = ApplicationTracer("example", self.base, api_key=self.api_key, capture_content=True)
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
            saved = self.store.application_trace(captured.id, self.user)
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
            tracer = ApplicationTracer("example", self.base, api_key=self.api_key, capture_content=capture_content)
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
                return self.store.application_trace(trace.id, self.user)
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

    def record_trace(self, client, question, status="OK", **attempt):
        tracer = TraceRecorder(
            "support-bot", lambda trace: client._request("POST", "/api/v1/application-traces", trace), True
        )
        try:
            with tracer.trace("answer") as trace:
                trace.record_content("question", question)
                trace.record_model_attempt("m", **attempt)
                if status == "ERROR":
                    raise RuntimeError
        except RuntimeError:
            pass
        return trace.id

    def test_application_traces_are_private_to_their_owner_and_admins(self):
        path, other = "/api/v1/application-traces", self.add_user("other@example.com")
        mine, theirs = self.record_trace(self.client, "my question"), self.record_trace(other, "their question")
        self.assertEqual([t["id"] for t in self.client._request("GET", path)], [mine])
        self.assertEqual(self.client._request("GET", path + "?search=their"), [])
        with self.assertRaises(ObservatoryAPIError) as error:
            self.client._request("GET", f"{path}/{theirs}")
        self.assertEqual((error.exception.status, str(error.exception)), (404, "Application trace not found"))
        self.users.set_admin(EMAIL, True)
        listed = {t["id"]: t["user"] for t in self.client._request("GET", path)}
        self.assertEqual(listed, {mine: EMAIL, theirs: "other@example.com"})
        self.assertEqual(self.client._request("GET", f"{path}/{theirs}")["id"], theirs)
        self.users.remove("other@example.com")
        self.assertIsNone(self.client._request("GET", f"{path}?search=their")[0]["user"])
        self.users.set_admin(EMAIL, False)
        self.assertEqual([t["id"] for t in self.client._request("GET", path)], [mine])

    def test_application_trace_list_shows_metrics_and_filters(self):
        path = "/api/v1/application-traces?"
        first = self.record_trace(self.client, 'Caf\u00e9 "menu" 100%?', ttft_ms=250, input_tokens=9, output_tokens=2)
        failed = self.record_trace(self.client, "leave days", status="ERROR")
        summary = self.client._request("GET", path + "search=caf%C3%A9%20%22MENU%22%20100%25")
        self.assertEqual([t["id"] for t in summary], [first])
        self.assertEqual(
            [summary[0][k] for k in ("model", "ttft_ms", "input_tokens", "output_tokens")], ["m", 250, 9, 2]
        )
        self.assertEqual(
            [t["id"] for t in self.client._request("GET", path + "status=ERROR&search=support-bot")], [failed]
        )
        self.assertEqual(self.client._request("GET", path + "since=2999-01-01T00:00:00Z"), [])
        self.assertEqual(self.request_error(path + "status=maybe")[0], 400)

    def chat_trace(self, client, answer=None, error=None, **attempt):
        tracer = TraceRecorder(
            "document-chat", lambda trace: client._request("POST", "/api/v1/application-traces", trace), True
        )
        try:
            with tracer.trace("chat") as trace:
                trace.record_candidates([{"chunk_id": "a", "score": 0.4}, {"chunk_id": "b", "score": 0.6}])
                with trace.span("retrieve.dense"):
                    pass
                with trace.span("generate"):
                    if error:
                        raise error
                trace.record_model_attempt("m", **attempt)
                trace.record_content("answer", answer)
        except type(error or ValueError()):
            pass
        return trace.id

    def test_application_metrics_summarize_only_visible_traces(self):
        path = "/api/v1/application-metrics"
        empty = self.client._request("GET", path)
        self.assertEqual((empty["total"]["requests"], empty["days"], empty["users"]), (0, [], None))
        usage = {"input_tokens": 10, "output_tokens": 20, "ttft_ms": 500, "latency_ms": 1500}
        self.chat_trace(self.client, "24 days [2]", **usage, finish_reason="stop")
        uncited = self.chat_trace(self.client, "24 days [7]", finish_reason="length")
        self.chat_trace(self.client, "I don\u2019t know.")
        self.chat_trace(self.client, error=TimeoutError())
        self.record_trace(self.add_user("other@example.com"), "theirs")
        metrics = self.client._request("GET", path)
        expected = {
            "requests": 4, "errors": 1, "answers": 3, "uncited": 1, "unknown": 1, "finished": 2, "cut_off": 1,
            "input_tokens": 10, "output_tokens": 20, "token_requests": 1, "ttft_p50_ms": 500, "ttft_requests": 1, "tokens_per_second": 20,
            "match_score": 0.6,
        }  # fmt: skip
        self.assertEqual({key: metrics["total"][key] for key in expected}, expected)
        self.assertGreater(metrics["total"]["duration_p95_ms"], 0)
        self.assertEqual([(e["key"], e["requests"]) for e in metrics["error_types"]], [("TimeoutError", 1)])
        self.assertEqual([(m["key"], m["requests"]) for m in metrics["models"]], [("m", 3)])
        listed = "/api/v1/application-traces?project=document-chat&model=m&signal="
        self.assertEqual([t["id"] for t in self.client._request("GET", listed + "uncited")], [uncited])
        self.assertEqual([t["id"] for t in self.client._request("GET", listed + "cut_off")], [uncited])
        self.users.set_admin(EMAIL, True)
        metrics = self.client._request("GET", path)
        self.assertEqual({u["key"]: u["requests"] for u in metrics["users"]}, {EMAIL: 4, "other@example.com": 1})
        self.assertEqual(self.request_error(path + "?days=91")[0], 400)

    def test_application_metrics_use_local_days_and_fill_in_older_traces(self):
        identifier = self.chat_trace(self.client, "24 days")
        with self.database.connect() as db:
            # 20:00 UTC two days ago is already the next day in India.
            db.execute(
                "UPDATE application_traces SET signals = NULL, "
                "started_at = (date_trunc('day', now() AT TIME ZONE 'UTC') - interval '28 hours') AT TIME ZONE 'UTC'"
            )
            utc = db.execute(
                "SELECT to_char(started_at AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS day FROM application_traces"
            )
            utc_day = utc.fetchone()["day"]
        self.assertEqual(self.store.application_traces(self.user)[0]["id"], identifier)
        self.store.add_missing_signals()
        path = "/api/v1/application-metrics?days=7&utc_offset="
        [in_utc], [in_india] = (self.client._request("GET", path + offset)["days"] for offset in ("0", "330"))
        self.assertEqual((in_utc["key"], in_utc["uncited"]), (utc_day, 1))
        self.assertGreater(in_india["key"], utc_day)
        self.assertEqual(self.client._request("GET", "/api/v1/application-metrics?days=1")["total"]["requests"], 0)

    def test_application_trace_records_error_without_changing_exception(self):
        tracer = ApplicationTracer("example", self.base, api_key=self.api_key)
        try:
            with self.assertRaisesRegex(RuntimeError, "private failure"):
                with tracer.trace("answer") as trace:
                    with trace.span("generation"):
                        raise RuntimeError("private failure")
            self.assertTrue(tracer.flush())
            saved = self.store.application_trace(trace.id, self.user)
            self.assertEqual(saved["status"], "ERROR")
            self.assertEqual(saved["spans"][0]["error_type"], "RuntimeError")
            self.assertNotIn("private failure", json.dumps(saved))
        finally:
            tracer.close()

    def test_application_trace_collector_rejects_bad_requests(self):
        with self.assertRaises(ValueError):
            self.client._request("POST", "/api/v1/application-traces", {"question": "not a trace"})
        with self.assertRaises(ObservatoryAPIError) as bad_get:
            self.client._request("GET", "/api/v1/application-traces/" + "a" * 32)
        self.assertEqual(bad_get.exception.status, 404)
        self.assertEqual(self.store.application_traces(self.user), [])

    def test_application_trace_delivery_failure_does_not_break_application(self):
        from unittest.mock import patch
        from urllib.error import URLError

        tracer = ApplicationTracer("example", self.base, api_key=self.api_key)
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

    def test_application_trace_truncates_excess_spans(self):
        tracer = ApplicationTracer("example", self.base, api_key=self.api_key)
        try:
            with self.assertLogs("observatory.tracing", level="WARNING"):
                with tracer.trace("answer") as trace:
                    for _ in range(101):
                        with trace.span("retrieval") as span:
                            span.record_count(1)
            self.assertTrue(tracer.flush())
            self.assertEqual(tracer.delivery_stats["failed"], 0)
            saved = self.store.application_trace(trace.id, self.user)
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
        environment = patch.dict("os.environ", {"OBSERVATORY_API_KEY": self.api_key})
        with patch.object(sys, "argv", ["example", "--url", self.base]), environment, redirect_stdout(output):
            main()
        self.assertIn("Trace delivered", output.getvalue())
        self.assertEqual(self.store.runs(), [])
        self.assertEqual(self.store.application_traces(self.user)[0]["project"], "example-app")

    def test_application_tracing_does_not_query_model_capabilities(self):
        from unittest.mock import patch

        tracer = ApplicationTracer("example", self.base, api_key=self.api_key)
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
        tracer = ApplicationTracer("example", self.base, api_key=self.api_key, capture_content=True, queue_size=1)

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
