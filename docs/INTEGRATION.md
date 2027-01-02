# Integrate an existing RAG project

Observatory can evaluate outputs your project already generated. You keep your retriever, vector database, prompt, model provider and application. The adapter only requires a stable prediction/evidence schema and independent evaluation labels.

## Three integration paths

1. **Dashboard:** Integrations → paste a JSON array or select JSON/JSONL → Evaluate supplied outputs.
2. **Python SDK:** `ObservatoryClient.evaluate(...)` submits existing predictions; `evaluate_pipeline(...)` executes your callback in your application process and submits the resulting predictions.
3. **HTTP:** `POST /api/v1/evaluations` accepts the same data contract from any language.

These are batch evaluation paths. They do not attach a live observer automatically to an existing deployment or reconstruct internal source spans. For explicitly instrumented Python applications, the separate application tracing flow below captures the original stages.

## Application tracing

With the dashboard running, execute `python -m examples.trace_application` from the repository root and inspect **Application traces**. Use `--capture-content` only for approved data; the example uses synthetic content. The SDK's `ApplicationTracer` works with explicitly instrumented Python functions; it does not automatically instrument frameworks or discover uninstrumented stages.

Each trace has a project, developer-supplied request name, ID, start time, duration, status and up to 100 ordered spans with parent IDs, timing and status. Spans optionally contain a count and explicitly recorded `question`, `context`, `prompt` or `answer` text. Application exceptions propagate unchanged; exception type, not exception message, is captured. Content capture is disabled by default, but names are always recorded, so never put user data or secrets in project, request or span names.

`capture_content=True` allows `span.record_content(field, text)` to send explicitly supplied content. Each content value must be a string of at most 20,000 characters; invalid values raise `ValueError`. This content is not comprehensively redacted and is retained in the local database. No original application content is sent to RAGAS or MLflow by this tracing flow. Only use approved data. This is separate from the existing evaluation flow, which has its own data-retention and provider-sharing behavior.

A completed application trace can also contain request-level content and correlation attributes:

```python
with tracer.trace("answer-question") as trace:
    trace.record_attribute("session_id", "session-123")
    trace.record_attribute("correlation_id", "correlation-456")
    trace.record_attribute("provider_request_id", "provider-request-789")
    trace.record_content("question", question)
    trace.record_content("prompt", prompt)
    trace.record_content("answer", answer)
```

Record ranked chunks and provider calls to fill the same **Retrieval candidates** and **Model attempts** sections that Trace explorer shows:

```python
trace.record_candidates([
    {"chunk_id": "policy-1", "source": "policy.pdf", "score": 0.91, "text": chunk_text},
])
trace.record_model_attempt("llama3.2:3b", provider="ollama", latency_ms=1200, ttft_ms=300,
                           input_tokens=850, output_tokens=64, finish_reason="stop")
```

Candidate `text` and `source` are discarded unless `capture_content=True`; `chunk_id` and `score` are always stored. Both views use one renderer, but live requests have no reference answer or quality scores because they are unlabeled.

Metrics use the last model attempt. Search and answer times come from spans whose names start with `retriev` and `generat`. Answer-quality checks cover document chat only: an answer counts as unsourced when it cites no listed passage, unless it says "I don't know".

`ttft_ms` is the optional time from calling the model to its first text, including any model loading but not retrieval.

The SDK delivers completed traces through a bounded, in-memory background queue. Queue overflow, oversized traces, and delivery errors are logged and counted. Additional spans beyond the 100-span limit are omitted, and the trace is marked truncated. `flush()` and `close()` return whether the queue drained; check `delivery_stats["failed"]` and `delivery_stats["dropped"]` to determine whether deliveries failed. There is no durable retry or guarantee of delivery on process exit. Create one tracer per application process, and close it on shutdown after active requests finish; a trace completed after closing is dropped. Use a separate trace for each request. Do not share a single trace across concurrent threads or asynchronous tasks; concurrent traces can share a tracer. The SDK supports loopback HTTP only.

For direct HTTP integrations, send an API key as `Authorization: Bearer <key>`. The SDK reads it from `OBSERVATORY_API_KEY` or the `api_key` argument.

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/v1/application-traces` | Store one validated, completed version-1 trace; maximum 256 KiB |
| GET | `/api/v1/application-traces?limit=100&offset=0` | List your traces with timing, TTFT and tokens; optional `search`, `status` (`OK`/`ERROR`), `since` (ISO time), `signal` (`uncited`, `unknown`, `cut_off`), `project` and `model` |
| GET | `/api/v1/application-traces/{id}` | Read the full stored trace |
| GET | `/api/v1/application-metrics?days=7&utc_offset=330` | Traffic, speed, tokens and answer quality of your traces, in total and by day, project, model and error |

The SDK emits the contract; see `observatory/application_traces.py` for its accepted fields. These traces are separate from experiment runs, contain no quality score, and do not require labeled questions. The dashboard displays the latest 100; API clients can paginate. Correlating traces with labeled tests, framework adapters, multi-user access, retention controls, and distributed ingestion are not implemented.

## Recommended: your project calls Observatory

You do not need to upload documents and run Observatory's built-in RAG pipeline.
Instead, save your independently labeled benchmark once, then submit only your
application's predictions against that benchmark.

1. In **Run experiments**, open a labeled benchmark JSON and save its version.
   Use your application's actual chunk IDs and corpus text, not independently
   rechunked copies whose IDs would differ. Uploading documents alone creates no
   labels.
2. Open **Integrations → Connect through the API**, select the benchmark and
   dev/test split, enter a versioned project name, and click **Generate API example**.
3. Copy the generated Python HTTP code into your application environment and
   replace `predict(question)` with your existing pipeline call. No Observatory
   package or third-party HTTP library is required for this example.
4. Run it on the machine hosting Observatory. Your pipeline receives only the
   question and returns `response` plus `contexts: [{id, text}]`, in retrieval
   rank order. The script submits the predictions and prints the job ID.
5. Inspect **Recent jobs**, then **Trace explorer** and **Experiments**. Change
   your pipeline configuration, rerun the same split, and compare the two runs.
   Do not use the test split repeatedly to tune your configuration.

### Direct HTTP contract

Fetch `GET /api/v1/datasets/{dataset_id}/questions?split=test` to obtain:

```json
{
  "dataset_id": "SAVED_BENCHMARK_ID",
  "split": "test",
  "cases": [{"id": "q1", "question": "What is the annual leave entitlement?"}]
}
```

This endpoint deliberately omits references, relevance labels and corpus text.
It is a generation/evaluation separation, not a permissions boundary: trusted
local clients can still read the full benchmark endpoint.

Submit `POST /api/v1/predictions` with:

```json
{
  "project": "support-rag-corpus-v1",
  "dataset_id": "SAVED_BENCHMARK_ID",
  "split": "test",
  "pipeline_config": {"version": "baseline", "model": "your-model"},
  "ragas": false,
  "mlflow": false,
  "predictions": [{
    "case_id": "q1",
    "response": "24 days. [policy-1]",
    "contexts": [{"id": "policy-1", "text": "Annual leave entitlement is 24 days."}],
    "latency_ms": 180
  }]
}
```

The service joins predictions with the saved questions, reference answers and
relevance labels, then queues the existing external evaluator. It does not
retrieve evidence or generate replacement answers. `split` defaults to `test`;
`latency_ms`, `pipeline_config`, `ragas` and `mlflow` are optional. Set RAGAS or
MLflow to true only after configuring the corresponding server integration.
Each prediction accepts only `case_id`, `response`, `contexts` and optional
`latency_ms`; it cannot replace saved labels.

Submit exactly one prediction per question in the selected split (1–500).
Missing, duplicate, wrong-split or unknown IDs fail explicitly before queuing,
so successful-only subsets cannot silently replace the intended evaluation set.
Do not silently skip failed application calls; fix/retry them or prepare a
separately reviewed failure cohort using the existing full-record API.
Missing relevant evidence must remain missing from `contexts` so retrieval
misses are measured honestly.

Send your API key as `Authorization: Bearer <key>` on the POST with `Content-Type: application/json`. The
response is HTTP 202 with a job ID; poll `GET /api/v1/jobs/{id}` until terminal.
Acceptance is not a quality pass. Refresh the dashboard to load newly completed
runs, or open them from **Recent jobs**.

With the optional Python SDK, the equivalent is:

```python
client = ObservatoryClient("http://127.0.0.1:8000")
cases = client.questions(dataset_id, split="test")
# Run YOUR pipeline on each case["question"] to build predictions.
job = client.evaluate_predictions(
    project="support-rag-corpus-v1",
    dataset_id=dataset_id,
    predictions=predictions,
    split="test",
    pipeline_config={"version": "baseline"},
)
print(client.wait(job["id"], timeout=600))
```

Keep the project/corpus version unchanged for comparisons only when the source
corpus really is unchanged. Register a new benchmark and version the project name
when the corpus changes. The external evaluator's fingerprint still uses the
project name and gold labels, not an independently verified external corpus.
This remains a loopback-only evaluation API, not a remote production
collector. In containers, loopback refers to that container; run the caller on
the host or arrange an approved local connection rather than exposing the
service publicly.

## Prediction schema

```json
{
  "project": "support-rag-corpus-v1",
  "pipeline_config": {"retriever": "my-retriever", "model": "my-model", "k": 3},
  "ragas": false,
  "mlflow": false,
  "records": [{
    "case_id": "q1",
    "question": "What is the annual leave entitlement?",
    "response": "24 days. [policy-1]",
    "contexts": [{"id": "policy-1", "text": "Annual leave entitlement is 24 days.", "source": "policy.pdf", "score": 0.9}],
    "reference": "24 days.",
    "relevant_ids": ["policy-1"],
    "slice": "direct",
    "latency_ms": 180
  }]
}
```

`case_id`, `question`, `response`, `contexts`, `reference`, `relevant_ids` and `slice` are required. `latency_ms` and context `source`/`score` are optional. The contexts array is ordered by retrieval rank. Context IDs must be stable and match your relevance annotations; missing gold evidence should remain missing from contexts so a retrieval miss can be measured.

`relevant_ids: []` together with `slice: "unanswerable"` means the corpus is known not to contain an answer. It never means unknown/unannotated relevance. Unlabeled production log ingestion is outside this API's scope. One external batch contains 1–500 records with unique case IDs.

External dataset fingerprints cover project/corpus version and the question/reference/relevance labels, excluding predictions. This permits comparing different configurations on the same gold set. The service cannot independently prove that your underlying external corpus stayed unchanged: include the corpus version in `project` and use immutable context IDs. Otherwise a paired comparison could be misleading.

## Python adapter

Install this repository with `pip install -e PATH_TO_RAG_OBSERVATORY`, then:

```python
import json
from observatory.client import ObservatoryClient

client = ObservatoryClient()
benchmark = json.load(open("my-benchmark.json", encoding="utf-8"))

def predict(question):
    # Replace these calls with your application functions.
    documents = my_retriever.invoke(question)
    response = my_generator(question, documents)
    return {
        "response": response,
        "contexts": [
            {"id": doc.metadata["chunk_id"], "text": doc.page_content}
            for doc in documents
        ],
    }

job = client.evaluate_pipeline(
    project="my-project-corpus-v1",
    benchmark=benchmark,
    pipeline=predict,
    split="test",
    pipeline_config={"retriever": "my-retriever", "model": "my-model"},
    ragas=False,
    mlflow=False,
)
print(client.wait(job["id"], timeout=600))
```

`my_retriever`/`my_generator` are placeholders to adapt to your actual application. The example shape resembles a common document interface, but Observatory has no dependency on that framework. A LlamaIndex-style result can be converted using its own text and metadata fields; plain Python can return dictionaries directly.

Only the question is passed to the callback. The client adds gold answers and relevance labels after obtaining the prediction. Callback duration is reported as caller-side pipeline latency. Exceptions in your callback propagate to your application before submission; the SDK does not invent predictions for failed calls. To evaluate a saved failure cohort, prepare and review an explicit prediction dataset rather than silently dropping errors.

The existing-generation step executes where your application calls the SDK, not inside Observatory's background worker. The service background job handles the submitted evaluation. Large or expensive application generation should use your application's own execution controls.

## HTTP endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/v1/session` | Signed-in user, parser/provider capabilities and limits |
| GET, POST | `/api/v1/api-keys` | List or create your API keys |
| DELETE | `/api/v1/api-keys/{id}` | Revoke an API key |
| POST | `/api/v1/jobs/{id}/cancel` | Cancel a queued or running job |
| POST | `/api/v1/jobs/{id}/retry` | Run a failed or cancelled job again |
| GET | `/api/v1/datasets` | Registered immutable benchmark metadata |
| GET | `/api/v1/datasets/{id}` | Full benchmark JSON |
| GET | `/api/v1/datasets/{id}/questions?split=test` | Case IDs and questions only for a labeled split |
| POST | `/api/v1/datasets` | Register validated benchmark; returns content-based ID |
| POST | `/api/v1/uploads` | Extract/chunk uploaded files; returns unlabeled benchmark |
| POST | `/api/v1/experiments` | Queue a built-in RAG experiment on a registered benchmark |
| POST | `/api/v1/evaluations` | Queue evaluation of existing predictions |
| POST | `/api/v1/predictions` | Join predictions to a saved benchmark and queue external evaluation |
| GET | `/api/v1/jobs` | Latest 30 public job statuses |
| GET | `/api/v1/jobs/{id}` | Progress, terminal status and resulting run ID |
| GET | `/api/v1/runs?limit=100&offset=0` | Paginated experiment reports |
| GET | `/api/v1/runs/{id}` | Single experiment report |
| GET | `/api/v1/traces?run={id}&limit=100&offset=0` | Paginated per-question records |
| GET | `/api/v1/trace/{id}` | Full trace record |
| GET | `/api/v1/compare?baseline={id}&candidate={id}` | Paired recall comparison |

Read-page `limit` is capped at 200. Invalid inputs receive 400/404, requests without valid credentials receive 401, cross-origin requests 403, and a full queue 429. Submission returns 202 with a job ID. It does not wait for LLM/judge requests to complete.

Errors return `{"error": "message"}`; malformed requests also include `details` with one `{field, message}` per problem. Statuses: 400 invalid request, 401 missing or invalid credentials, 403 foreign origin, 404 unknown ID, 409 conflict, 413 body too large, 429 queue full or rate limited, 503 database or model unavailable. Interactive documentation is served at `/docs`.

For direct HTTP clients, send `Authorization: Bearer <key>` with every request. Create a key in the dashboard. Do not include credentials in URLs.

Built-in experiment payload:

```json
{"dataset_id":"REGISTERED_ID","strategy":"bm25","top_k":3,"split":"dev","mode":"offline","ragas":false,"mlflow":false}
```

Upload payload:

```json
{"name":"My documents","chunk_words":300,"overlap_words":50,"files":[{"name":"policy.pdf","content_base64":"BASE64_FILE_BYTES"}]}
```

The raw JSON body has a 30 MiB limit, accounting for base64 expansion. The extracted input bytes have a separate 20 MiB batch limit. Uploaded files are parsed from bytes, not written to arbitrary server paths.

## Observability semantics

- `evaluate.external` is an Observatory evaluation trace root. It is not the original application's end-to-end trace.
- Nested evaluator spans show ID-based metrics, proxies and optional RAGAS calls.
- `source_latency_ms` is caller-reported; `latency_ms` measures local evaluation wall time.
- Source pipeline p95 is reported with the number of records that supplied latency. Missing source durations remain missing.
- External generation tokens and costs are not collected by this adapter. They remain unknown.
- To capture your original retrieval/generation/tool spans, instrument your application with its tracing framework independently.

## Credentials and data

For external RAGAS evaluation, configure the judge and embeddings in the Observatory server environment (Ollama with downloaded local models, or a hosted provider with credentials). The client does not send provider credentials. External RAGAS can evaluate saved answers from any generator provider; it only requires the configured evaluation provider to work.

Application traces belong to the user whose API key sent them and are visible only to that user and admins. When a user is removed, their traces remain visible to admins. All other data is shared between accounts. There are no remote deployments or public CORS configuration here. Use one server process, because rate limits are counted in memory.

Local reports preserve supplied data. RAGAS may transmit questions, references, answers and contexts to its configured judge/embedding providers. MLflow traces preserve selected evaluation data when enabled. Use approved documents/destinations and add comprehensive access control/redaction before processing sensitive workloads.
