# RAG Observatory

A local evaluation workbench for document question answering: **run experiments from the dashboard, evaluate an existing project's outputs, inspect traces, compare retrieval quality, and optionally publish MLflow/RAGAS results**.

The project measures which configuration works on a labeled question set and helps explain failures. It does not train a neural model. Its default generator extracts sentences from evidence; live LLM generation and RAGAS judging are explicit options.

## Get the code from GitHub

The easiest way to try RAG Observatory is Docker Desktop. It provides the dashboard, worker, PostgreSQL, MLflow and an Ollama local-model service without requiring a native Python environment.

```powershell
git clone https://github.com/harshita-commits/RAG-Observatory.git
cd RAG-Observatory
```

Requirements:

- Git
- Docker Desktop with Linux containers and Docker Compose
- Python 3.11+ only for native or SDK/CLI use (Docker is not required for cloning the repository)
- Node.js 22.12+ only when developing the frontend outside Docker
- Internet access for the first Docker image, Python package and Ollama model downloads

Continue with **[Run the complete stack with Docker](#run-the-complete-stack-with-docker-local-llama)** for the quickest setup, or **[Start MLflow and the dashboard](#start-mlflow-and-the-dashboard)** for native Windows development.

## Run the complete stack with Docker (local Llama)

Requirements: Docker Desktop running Linux containers, Docker Compose, internet for the first image/model downloads, and enough disk/RAM for the model. `docker/compose.yaml` enables NVIDIA GPU passthrough (`driver: nvidia`) for the `ollama` service (`LLAMA_ARG_FIT_TARGET=1150` is tuned for 4 GB VRAM GPUs; the chat model stays loaded for an hour after use, set by `OLLAMA_KEEP_ALIVE`); remove the `deploy.resources.reservations.devices` block in `docker/compose.yaml` on CPU-only machines.

Run these commands **from the cloned `RAG-Observatory` directory**. Stop native dashboard/MLflow/Ollama processes occupying ports 8000/5000/11434 first.

```powershell
.\docker\docker.ps1 up -d --build
.\docker\docker.ps1 exec ollama ollama pull llama3.2:3b
.\docker\docker.ps1 exec ollama ollama pull nomic-embed-text
.\docker\docker.ps1 exec ollama ollama pull qwen2.5vl:3b   # optional: image descriptions
.\docker\docker.ps1 ps
```

Optional one-question integration check after startup (uses only synthetic leave-policy evidence):

```powershell
.\docker\docker.ps1 exec -T dashboard python -u examples/smoke_local.py
```

This submits a real dashboard job with Llama, three RAGAS metrics and MLflow enabled. It creates a small benchmark/run in the Docker database; it is not a measure of model quality. The local judge requests JSON output explicitly because RAGAS validates structured responses. `OLLAMA_NUM_THREADS` defaults to four in the app to limit CPU contention; generation/judge requests have a configurable 600-second timeout. A failed or invalid judge response remains a visible failure, never a fabricated score.

On Linux/macOS use `docker compose -f docker/compose.yaml` in place of `.\docker\docker.ps1`. The PowerShell wrapper also handles Docker Desktop installations where the bundled Compose executable exists but `docker compose` is missing from PATH.

Open [Dashboard](http://127.0.0.1:8000) and [MLflow](http://127.0.0.1:5000). After model downloads finish, refresh the dashboard. Choose **Example leave policy**, **BM25**, **top-k 1**, **dev**, **Live LLM (ollama / llama3.2:3b)**, then enable RAGAS and MLflow and run the experiment. CPU RAGAS makes several judge requests per question and can take minutes. Start with one or two labeled questions before a larger batch.

```mermaid
flowchart LR
    Browser[Dashboard on localhost:8000] --> API[Experiment worker]
    API --> Retrieval[BM25 / TF-IDF / RRF evidence retrieval]
    Retrieval --> Llama[Ollama: Llama answer]
    Llama --> Judge[RAGAS: Llama judge + local embeddings]
    Judge --> Results[PostgreSQL runs and traces]
    API --> MLflow[MLflow on localhost:5000]
```

The application image is **`rag-observatory:local`**, built from `docker/Dockerfile`. Compose runs five services: dashboard, worker, MLflow, Ollama and PostgreSQL (port 5433). The app and MLflow run as a non-root user. All ports are published only on `127.0.0.1`: a host notebook can use Ollama at `http://127.0.0.1:11434`, while containers use `http://ollama:11434` on the Compose network. One worker runs uploads and experiments in the background.

Four named volumes persist Observatory runs/uploads, MLflow metadata/artifacts, document chunks and Ollama model weights. They are separate from the existing native `artifacts/` folder, which remains untouched. Upload documents again in the Docker dashboard if needed. The build context excludes native artifacts, credentials and the virtual environment; private uploaded documents are not baked into the image.

Useful commands:

```powershell
.\docker\docker.ps1 logs --tail 80 dashboard mlflow ollama
.\docker\docker.ps1 stop          # pause; keeps containers and volumes
.\docker\docker.ps1 start         # resume existing containers
.\docker\docker.ps1 down          # remove containers/network; keep volumes
.\docker\docker.ps1 up -d         # recreate using persisted data/models
```

Do not add `down -v` unless you intend to delete the persisted data and model weights. Back up both metadata and artifacts before migration. To change model size, set `GENERATOR_MODEL` and/or `JUDGE_MODEL` in your shell (or a Compose `.env`), pull those model tags, and recreate the dashboard with `up -d`. Model downloads are separate from the application image. Llama is an **open-weight model under Meta's license**; review the [model information](https://ollama.com/library/llama3.2) for intended use. Ollama's [official Docker guide](https://docs.ollama.com/docker) covers GPU configuration.

Using the same small model for answers and judging is a convenient demonstration with correlated failure risks. For credible research, compare to human labels and a stronger, separately chosen judge; evaluate agreement and failure slices before treating scores as reliable. Local inference avoids hosted API charges but still consumes compute. Token usage comes from Ollama's actual prompt/output counters; cost remains **unpriced** unless you explicitly configure rates, and does not measure electricity or hardware cost. Built-in experiments use lexical retrieval; document chat uses the embedding model for vector search.

## Sign in and create an API key

Open [the dashboard](http://127.0.0.1:8000), select **Create an account**, and sign up with an email and a password of at least 12 characters. Then sign in. Sign out first to create another account.

Anyone who can reach the dashboard can create an account. Email addresses are not verified; do not expose this service to untrusted users. Collections, datasets, experiments and jobs are shared between accounts.

An administrator can also create a user from the command line:

```powershell
.\docker\docker.ps1 exec dashboard python -m observatory user you@example.com
```

The same command resets a password, and `--remove` deletes a user with their sessions and API keys. Application traces, including document chats, are private to the user or API key owner who made them; `--admin` lets a user see everyone's, and `--no-admin` undoes it. Collections, datasets, experiments and jobs are shared by everyone with an account. Programs and notebooks need an API key: create one under **Settings** in the dashboard and set it as `OBSERVATORY_API_KEY`. You can also list or revoke keys there.

## Chat with your documents

Create a collection and upload files under **Documents**, then ask questions under **Document chat**. Conversation history remains in the current page only; leaving the page clears it. You can also use the API (`/docs`), the Python client or [rag.ipynb](rag.ipynb):

```python
from observatory.client import ObservatoryClient

client = ObservatoryClient()
collection = client.create_collection("Policies")
document = client.upload_document(collection, "leave-policy.pdf")
client.wait(document["job_id"], timeout=3600)
print(client.ask(collection, "How many leave days do I get?")["answer"])
```

PDF text, tables and scanned pages (OCR), spreadsheets and the other formats below are supported, up to 30 MiB per file. `vision=True` also describes diagrams and reads tables from images; this can take a minute or more per page. Answers stream with numbered sources, and each one is recorded under **Application traces**.

Scanned two-column pages are read one column at a time. Recognized patent claims are kept together where their length and page boundaries allow. Search uses embeddings, except that chunks naming a figure, table or claim from the question ("figure 9", "claim 1", "main claim") rank first. An unnumbered patent-claims question also looks for the claims section and its following text chunks. A fixed `top_k` may not cover every claim in a long patent.

`client.document_chunks(document_id, limit=100, offset=0)` (GET `/api/v1/documents/{document_id}/chunks`) returns the stored chunks in order, so you can check whether text, tables and image descriptions were extracted; `limit` is capped at 200. Changes to extraction code or models do not update stored chunks: upload the document to a new collection, or delete the original document and upload it again.

Collections live in PostgreSQL with pgvector. Outside Docker, set `DATABASE_URL`. PDF reading uses PyMuPDF, which is licensed under the AGPL or a commercial licence.

## Verified local setup

Verified on **20 October 2026** in the project's isolated `.venv`; the system Python packages were not changed.

| Component | Installed version | Verification |
| --- | --- | --- |
| Python | 3.13.3 | Project environment and regression suite |
| RAGAS | 0.2.15 | Real faithfulness, response relevancy and context recall metric constructors initialize |
| MLflow | 3.17.1 | Dashboard experiment saved metrics, artifacts and nested traces to the real local server |
| LangChain | 0.3.30 | Compatible 0.3-series dependency stack |
| Document parsers | See `requirements.txt` | PDF, DOCX, PPTX and XLSX extraction tests pass |

`pip check` reports no broken requirements. Local Llama generation and RAGAS are supported through Ollama without cloud credentials. The Docker section above describes that setup; hosted provider requests remain untested.

Supported version ranges are in [requirements.txt](requirements.txt), grouped by purpose.

## Start MLflow and the dashboard

Python 3.11+ is required. The SDK needs only the standard library; everything else needs `requirements.txt` and a running PostgreSQL (`.\docker\docker.ps1 up -d postgres`).

For a native dashboard, build the React interface after installing Node.js 22.12 or later:

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
```

Docker builds these assets automatically. Repeat the build after frontend changes.
Run `npm --prefix frontend test` for the frontend tests. Dashboard navigation uses URL fragments, so pages can be reloaded and shared without a server-side route for each screen. Trace filters and unsaved drafts are held in memory and cleared on reload or sign-out.

Clone the repository and create the native environment as described above. Start the services in **two separate PowerShell terminals**. If a service is already listening on its port, use the existing service or stop it before starting another instance.

Terminal 1 — MLflow tracking:

```powershell
cd RAG-Observatory
.\.venv\Scripts\python.exe -X utf8 -m mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///artifacts/mlflow.db --artifacts-destination ./artifacts/mlartifacts
```

Terminal 2 — Observatory dashboard:

```powershell
cd RAG-Observatory
.\start-dashboard.ps1
```

Open [RAG Observatory](http://127.0.0.1:8000), then choose **Run experiments**. The built-in SaaS and leave-policy benchmarks are registered automatically. You do not need to run a CLI experiment first.

The launcher uses `.venv\Scripts\python.exe`, so it sees the project's installed RAGAS, MLflow and document parsers. It accepts `-Port 8001` for a different port. For a minimal setup, run `python -m pip install -e ".[server]"`, then `python -m observatory serve --port 8000` and, in another terminal, `python -m observatory worker`. Interactive API documentation is at `/docs` (its page assets load from a public CDN); the schema is at `/openapi.json`.

| Service | Default address | Purpose |
| --- | --- | --- |
| Observatory | [http://127.0.0.1:8000](http://127.0.0.1:8000) | Upload evidence, label questions, launch jobs and compare results |
| MLflow | [http://127.0.0.1:5000](http://127.0.0.1:5000) | Inspect tracked Runs, artifacts and request traces |

The launch scripts use the project environment and UTF-8 mode. Environment activation is optional. Equivalent direct commands, from the project directory, are:

```powershell
# Terminal 1
.\.venv\Scripts\python.exe -X utf8 -m mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///artifacts/mlflow.db --artifacts-destination ./artifacts/mlartifacts

# Terminal 2
.\.venv\Scripts\python.exe -X utf8 -m observatory serve --port 8000

# Terminal 3
.\.venv\Scripts\python.exe -X utf8 -m observatory worker
```

For a first check without an API key: select **Example leave policy**, use **BM25**, **top-k 1**, **dev**, **Offline extractive baseline**, enable **MLflow tracking**, and click **Run experiment**. Its completed result appears in Observatory; its tracking data appears under the `rag-observatory` MLflow experiment. Inspect **Traces** for the span tree. Standard experiment Runs are also available through MLflow's model-training view; this project does not submit MLflow-native GenAI evaluation jobs.

To stop a service, press `Ctrl+C` in its terminal. Jobs interrupted by a restart start again automatically. Save any unsaved benchmark draft before refreshing the browser.

## Trace an existing Python application

Application tracing records stages from your own pipeline without a benchmark or model-provider account. Start the dashboard in one terminal (`python -m observatory serve`), then from the repository root in another terminal run:

```powershell
python -m examples.trace_application
```

Open **Application traces**, refresh, and inspect the `example-app` request. The example uses synthetic documents and a simple generator; replace those functions with your own application calls. No retrieval or generation is performed by Observatory.

```python
from observatory.tracing import ApplicationTracer

tracer = ApplicationTracer("my-app")  # create once, not per request
try:
    with tracer.trace("answer-question") as trace:
        with trace.span("retrieval") as span:
            documents = my_retriever(question)
            span.record_count(len(documents))
        with trace.span("generation"):
            answer = my_generator(question, documents)
finally:
    tracer.close()  # flush pending traces during application shutdown
    print(tracer.delivery_stats)
```

Only the stages you instrument are visible. By default, no question, context, prompt or answer text is captured. For approved data only, initialize with `capture_content=True` and explicitly call `span.record_content("question"|"context"|"prompt"|"answer", text)`. The example's `--capture-content` option demonstrates this with synthetic data. This opt-in stores the supplied text locally; it does not guarantee PII or secret removal. Project and stage names are always stored, so keep sensitive data out of them.

The SDK uses a bounded background queue; failures and dropped traces are logged and counted in `delivery_stats` and do not prevent an application answer. `flush(timeout=5)` and `close(timeout=5)` return whether pending deliveries finished, not whether they succeeded; check `delivery_stats` for failures. Delivery is best effort, not durable: process termination or collector outages can lose traces. The default queue holds 128 traces; each trace is limited to 100 spans and 256 KiB. Tracing is local-only and needs an API key. See [integration details](docs/INTEGRATION.md#application-tracing) for the HTTP contract and limitations.

Application traces may also carry request-level attributes and captured content:

```python
with tracer.trace("answer-question") as trace:
    trace.record_attribute("session_id", "session-123")
    trace.record_attribute("correlation_id", "correlation-456")
    trace.record_content("question", question)
    trace.record_content("answer", answer)
```

Built-in and external experiment requests retain a request ID, request metadata, the question and reference answer, retrieved context, assembled prompt where available, answer, retrieval candidates, and model attempt metadata. Open a row in **Trace explorer** to inspect these fields in the dashboard.

## Dashboard workflow

1. Choose a registered benchmark, or import documents / a labeled benchmark JSON.
2. Inspect extracted chunks and source locations. Add questions with gold evidence IDs and reference answers, or edit the complete JSON.
3. Save your changes as a new immutable benchmark version.
4. Select strategy, top-k, question split, generation mode and optional integrations.
5. Click **Run experiment**. A background job reports progress without blocking the page.
6. Open its result in Trace explorer, Evaluation or Experiments.

A job's `COMPLETE` status means the pipeline finished without request errors. It can still fail quality gates. A failed request produces a `FAILED` run; setup failures produce a failed job without a run. Refresh after experiments started through the CLI or SDK. The job list refreshes automatically while the workbench/integration view is open.

## What it evaluates

```mermaid
flowchart TD
    A[Documents in multiple formats] --> B[Extract text with source locations]
    B --> C[Overlapping evidence chunks]
    Q[Independently labeled questions] --> D[Benchmark version]
    C --> D
    D --> E[Queued experiment]
    E --> F[TF-IDF / BM25 / RRF retrieval]
    F --> G[Offline extraction OR live LLM generation]
    P[Your existing RAG project] --> O[Supplied answers and contexts]
    O --> H[Evaluation metrics and optional RAGAS]
    G --> H
    H --> I[PostgreSQL + dashboard]
    H -. Optional .-> M[MLflow Runs and connected evaluation spans]
```

Gold answers and relevance labels go to the evaluator, never to the built-in retriever/generator or the SDK's pipeline callback. The corpus may be shared across dev/test questions; the held-out element is the evaluation question set.

## Document formats

PDF and Office files need the optional parsers. Install the project requirements in the environment that runs the server:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

| Type | Extraction | Limits |
| --- | --- | --- |
| TXT / Markdown | UTF-8 text | Other encodings need conversion |
| CSV / TSV | Header/value rows, row numbers | Flat text representation, not a spreadsheet reasoning engine |
| JSON / JSONL | JSON content, item positions | Structural semantics are serialized into text |
| HTML | Visible text, excluding script/style content | No JavaScript rendering or URL fetching |
| PDF | Embedded text by page | No OCR; a page with no text explicitly rejects the import; upload scans to document chat instead |
| DOCX | Body paragraphs and tables in document order | Headers, footnotes, images and complex layouts are not fully represented |
| PPTX | Shape text and tables with slide numbers | No image/OCR content or slide-layout understanding |
| XLSX | First-row headers and cached cell values, sheet/row locations | No formula recalculation; caches may be absent; no chart/image extraction |

Legacy `.doc`, `.ppt`, `.xls`, encrypted PDFs and image files need preprocessing. A format extension being supported does not imply perfect layout extraction. Inspect the evidence preview before labeling.

The dashboard accepts multiple files. Each file is limited to 10 MiB, the batch to 20 MiB and 100 files. Office archives also have a 64 MiB uncompressed-size limit. Unsupported or empty files return explicit errors rather than silently disappearing. Parsing is local; parsers do not execute macros or fetch external sources.

Each chunk retains a source path plus page/sheet/row/slide metadata where available, section index and zero-based word offsets. IDs include a path hash, section index and word start; the full dataset hash detects changed content. Chunk IDs alone are not content hashes. New parser/chunking versions can invalidate old labels.

## Build a benchmark on your documents

You can do this through the dashboard, or use the CLI:

```powershell
.\.venv\Scripts\python.exe -m observatory ingest --documents ./my-documents --output ./artifacts/my-benchmark.json --chunk-words 300 --overlap-words 50
```

Use an input directory containing only supported source files; the importer rejects unsupported files. The default creates windows of at most 300 whitespace-separated words with 50-word overlap within each extracted section. An output file is never overwritten.

The importer cannot invent trustworthy evaluation ground truth. It creates `cases: []`; add independently checked questions before running experiments. A complete, small example is in `examples/benchmark.json`.

```json
{
  "id": "q-dev-001",
  "split": "dev",
  "slice": "direct",
  "question": "What is the annual leave entitlement?",
  "relevant_ids": ["REPLACE_WITH_A_REAL_CHUNK_ID"],
  "reference": "Annual leave entitlement is 24 days per calendar year."
}
```

`split` is `dev` or `test`. Question IDs are unique. Every relevant ID must exist in the benchmark corpus. Use `slice: "unanswerable"` together with `relevant_ids: []` for an intentionally unanswerable question; an empty list never means “not labeled yet.” The reference answer is not copied from a pipeline prediction.

Include direct, paraphrase, multi-hop, adversarial and unanswerable questions. Keep near-duplicates in one split to reduce leakage. Label an explicit evidence-unit policy: requiring every redundant overlapping chunk can distort chunk-level recall. This version does not consolidate equivalent chunks into document-level evidence groups.

Use dev to select settings, then evaluate the chosen configuration on held-out test questions. Include answerable and unanswerable cases in both splits to assess all built-in gates. A missing unanswerable subgroup causes its gate to fail rather than manufacturing a score.

```powershell
.\.venv\Scripts\python.exe -m observatory run --dataset examples/benchmark.json --strategy bm25 --top-k 1 --split dev
.\.venv\Scripts\python.exe -m observatory sweep --dataset ./artifacts/my-benchmark.json --split dev
.\.venv\Scripts\python.exe -m observatory run --dataset ./artifacts/my-benchmark.json --strategy bm25 --top-k 3 --split test
.\.venv\Scripts\python.exe -m observatory compare BASELINE_RUN_ID CANDIDATE_RUN_ID
```

`top_k` must not exceed corpus size. The sweep evaluates TF-IDF/BM25/RRF at k in {1,3,5}, omitting impossible k values. `run` and `sweep` exit 1 on a failed quality gate while preserving results. `demo` generates three bundled dev baselines and intentionally tolerates weak quality gates.

## Integrate with an existing project

**Easiest API connection:** save a labeled benchmark using your application's
chunk IDs, then open **Integrations → Connect through the API**. Select the
benchmark/split and generate a copyable Python HTTP example. Replace its
`predict(question)` function with your own pipeline call; no Observatory package
installation is needed in your application's environment.

Your project fetches question IDs/text from
`GET /api/v1/datasets/{id}/questions?split=test`, then sends just
`{case_id, response, contexts, latency_ms?}` predictions to
`POST /api/v1/predictions`. Observatory attaches the saved evaluation labels and
evaluates your real outputs, without running its built-in RAG pipeline.
Submit every question in the selected split; incomplete batches fail explicitly.
See the [step-by-step API connection guide](docs/INTEGRATION.md#recommended-your-project-calls-observatory)
for the payload, API key and result polling.

Use **Integrations** in the dashboard to submit a JSON array or JSONL file containing answers and contexts your project already generated. This does not replace your retriever or model provider.

For Python projects, install this local package in their environment:

```powershell
python -m pip install -e 'C:\path\to\rag-observatory'
```

```python
from observatory.client import ObservatoryClient

client = ObservatoryClient("http://127.0.0.1:8000")
job = client.evaluate(
    project="support-rag-corpus-v1",
    pipeline_config={"retriever": "your-retriever", "model": "your-model"},
    records=[{
        "case_id": "q1",
        "question": "How many annual leave days are available?",
        "response": "24 days. [policy-1]",
        "contexts": [{"id": "policy-1", "text": "Annual leave is 24 days."}],
        "reference": "24 days.",
        "relevant_ids": ["policy-1"],
        "slice": "direct",
        "latency_ms": 180
    }],
    ragas=False,
    mlflow=False,
)
print(client.wait(job["id"]))
```

The client also offers `evaluate_pipeline(project, benchmark, pipeline, split="test")`. Your callback receives **only the question**, runs locally in your application and returns `{response, contexts}`. The client combines predictions with gold labels afterwards. It works with custom Python, LangChain, LlamaIndex or other frameworks through this explicit output contract; dedicated framework auto-instrumentation is not implemented.

Run the credential-free integration example while the server is running:

```powershell
.\.venv\Scripts\python.exe -m examples.integrate_existing_project
```

External evaluation creates evaluation spans only. It cannot reconstruct your application's original internal retrieval/generation spans. Caller-reported pipeline latency is stored separately from measured evaluation latency. External token usage/cost is unknown in this adapter rather than invented. For full application traces, instrument your application independently with MLflow or OpenTelemetry.

See [the integration API and adapter guide](docs/INTEGRATION.md) for schemas, endpoints, compatibility and data handling.

## Metrics and experiment design

| Metric | Meaning | Important limitation |
| --- | --- | --- |
| Recall@k | Fraction of gold evidence IDs retrieved | Dependent on complete, consistent labels |
| MRR | Reciprocal rank of first relevant result | Can hide missing additional multi-hop evidence |
| nDCG | Binary relevance with logarithmic rank discounts | Normalized at the returned ranking cutoff |
| Lexical F1 proxy | Content-word overlap with reference | Penalizes correct paraphrases; not semantic accuracy |
| Citation validity proxy | Citation IDs present in retrieved contexts | Does not verify support for the associated claim |
| Abstention accuracy | Declines on explicitly unanswerable cases | Phrase-based check recognizes “I do not know” |
| RAGAS faithfulness | Judge assesses claim support in context | A model judgment, not independent truth |
| RAGAS response relevancy | Judge/embedding assessment of question-response alignment | Relevance alone does not establish correctness |
| RAGAS context recall | Judge assesses reference-information coverage in context | Different from ID-based recall |

Unanswerable questions are excluded from retrieval metrics and scored separately. RAGAS skips those cases here. Mean confidence intervals use question-level percentile bootstrap: 2,000 draws, seed 42. Comparisons resample paired recall differences on matching question IDs, dataset versions and evaluator settings. Failed request batches cannot be compared to avoid complete-case selection bias. There is no multiple-comparison correction or clustered bootstrap.

Built-in experiment gates are recall >= 0.90, zero pipeline errors, and perfect abstention on the labeled unanswerable subset. They are point-estimate demonstration gates, not statistical certification. They do not enforce a RAGAS threshold. External batches gate pipeline errors only; inspect other quality metrics separately.

The shipped SaaS benchmark has 16 evidence documents and 24 authored questions, split equally into dev/test. Its small sample size does not establish production quality. The Distribution shift page compares only those built-in cohorts' content-token lengths using PSI; it is not live drift monitoring for uploaded projects.

## Enable live LLM generation and RAGAS scoring

Use **Ollama** for local Llama generation, RAGAS judging and embeddings without an OpenAI API key. The Docker stack below configures this automatically. `live` means a real model call, including a local model; it does not imply a paid API.

For a native dashboard connected to an Ollama installation, first pull `llama3.2:3b` and `nomic-embed-text` using Ollama, then configure the server terminal:

```powershell
$env:LLM_PROVIDER = 'ollama'
$env:OLLAMA_BASE_URL = 'http://127.0.0.1:11434'
$env:GENERATOR_MODEL = 'llama3.2:3b'
$env:JUDGE_MODEL = 'llama3.2:3b'
$env:EMBEDDING_MODEL = 'nomic-embed-text'
$env:MODEL_TIMEOUT_SECONDS = '600'
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
.\start-dashboard.ps1
```

The native environment needs the updated `requirements.txt`, including `langchain-ollama`. Ollama must be reachable from the server. The Compose Ollama service has no published host port; use the full Docker stack, or a separate native Ollama installation for native mode.

Refresh the dashboard and choose **Live LLM (ollama / llama3.2:3b)**. Enable **RAGAS judge** and optionally **MLflow tracking**. Generation is enabled when its configured model is present; judging additionally requires the judge and embedding models. Failed requests are reported rather than replaced with offline answers. For saved predictions from any existing application, enable RAGAS on **Integrations**; generation stays in your own application.

For the optional hosted provider, set `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `GENERATOR_MODEL=gpt-4o-mini`, `JUDGE_MODEL=gpt-4o-mini` and `EMBEDDING_MODEL=text-embedding-3-small` in the native server terminal. Restart the server after changing environment variables. Compose deliberately defaults to Ollama and passes no cloud key.

Equivalent CLI evaluation:

```powershell
.\.venv\Scripts\python.exe -m observatory run --dataset examples/benchmark.json --strategy bm25 --top-k 1 --split dev --mode live --ragas --mlflow
```

The model names are configurable examples; account access may vary. The browser displays server capabilities but never receives the provider key. Environment variables apply to processes started from that terminal. `.env.example` documents variables and is **not automatically loaded**. Keep credentials out of benchmark JSON and source control.

## Install on another machine or rebuild the environment

The current installation was verified on Windows/Python 3.13.3. To create a fresh project environment with compatible dependency ranges:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The direct MLflow command in the native setup uses the same project environment, stores tracking metadata in `artifacts/mlflow.db`, and serves artifacts from `artifacts/mlartifacts`. Open [MLflow](http://127.0.0.1:5000). Keep that terminal running while using MLflow-enabled experiments.

The RAGAS adapter remains pinned to its v0.2.15 API; LangChain packages are constrained to the compatible 0.3 series. RAGAS needs a working judge and embedding provider: either downloaded local models in Ollama or hosted-provider credentials. Installing the library alone does not provide a model service.

Windows launchers/CLI use UTF-8 output so MLflow's Unicode run links do not fail a completed job. The console behavior has a dedicated regression test.

Dashboard controls explicitly select model evaluation and MLflow integrations. `--mode live --ragas --mlflow` enables the same options through the CLI. Built-in RAGAS requires live generation in this implementation; external evaluation can judge existing responses without invoking generation. Judge/provider failures are visible and never silently converted to offline success.

MLflow [Run metrics and artifacts](https://mlflow.org/docs/latest/genai/tracing/app-instrumentation/manual-tracing/) record experiment configurations; connected spans record individual request/evaluation inputs, outputs, statuses and timings. RAGAS uses its pinned [v0.2.15 single-turn API](https://docs.ragas.io/en/v0.2.15/concepts/metrics/available_metrics/faithfulness/), with a configurable judge and embeddings. Offline proxies never masquerade as RAGAS scores.

Live built-in token usage comes from the provider. Offline token counts are labeled word-token estimates. Generator cost remains unpriced unless `INPUT_USD_PER_MILLION` and `OUTPUT_USD_PER_MILLION` are explicitly supplied. Judge/embedding costs, retries and failed-request costs are not fully accounted for. A hard prompt-token budget is not yet enforced.

## Storage, execution and security scope

- PostgreSQL: users, runs, traces, immutable benchmark versions, jobs, collections and document chunks.
- `artifacts/documents/`: uploaded files.
- Queue states: `QUEUED`, `RUNNING`, `COMPLETE`, `FAILED`, `CANCELLED`.
- One worker processes jobs serially. Jobs survive restarts: an interrupted job starts again from the beginning, up to three times. Jobs can be cancelled, and failed or cancelled jobs retried. A second worker waits as a standby.
- Up to eight queued/running jobs and 500 questions per job. These are local guardrails, not demonstrated capacity guarantees.
- HTTP run/trace reads use `limit`/`offset` pagination. The dashboard currently displays the latest 100 runs and first 100 traces per selected run. API clients can retrieve further pages.

Every API request needs a browser session or API key, except sign-in and `/api/v1/health`. Passwords are hashed with scrypt; tokens are stored only as hashes. Sign-in allows 10 attempts per five minutes, and each user 600 requests per minute, counted within the one server process. All ports are published on loopback only. Before exposing the service, set `POSTGRES_PASSWORD` and put an HTTPS proxy in front of it.

Local reports retain evidence, questions and responses. Telemetry email/key redaction is deliberately limited. Built-in MLflow-enabled runs upload the entire benchmark artifact. External MLflow evaluation stores supplied answers and context-derived judging data in traces. Live generation/RAGAS sends relevant data to configured providers. Use approved data and destinations; no remote integration is enabled by default.

## Scale and résumé evidence

See [scaling measurements and design limits](docs/SCALABILITY.md) and [the interview/résumé guide](docs/INTERVIEW_GUIDE.md). The current system is a single-host research workbench, not a distributed production monitoring platform.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
# Or, if pytest is also installed in this environment:
.\.venv\Scripts\python.exe -m pytest tests -q
```

Lint and format with `python -m pip install -r requirements.txt`, then `python -m ruff check .` and `python -m ruff format .`.

The test suite covers numerical formulas, optimized/full-scan score parity, paired comparisons, provenance, custom labels, actual optional document parsers, HTTP security/validation, asynchronous jobs/recovery/backpressure, application tracing, SDK integration, external evaluation, provider readiness, native Ollama token usage and Windows UTF-8 console output. The Windows-only console test skips on Linux; parser tests skip if their optional libraries are absent, and database tests need PostgreSQL, using a temporary schema for each test. Unit-level provider/MLflow contracts use fakes. Real local provider verification uses `examples/smoke_local.py`; hosted generation and RAGAS scoring have not been tested with paid provider calls.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| RAGAS is installed but its checkbox is disabled | For Ollama, start the service and pull the configured judge and embedding models; for OpenAI, set the server key. Refresh and select live generation for built-in experiments |
| MLflow job cannot connect | Start the MLflow command shown in the native setup; check that the server's `MLFLOW_TRACKING_URI` matches its address |
| “Sign in or send a valid API key” | Sign in again, or set `OBSERVATORY_API_KEY` to a current key |
| Jobs stay `QUEUED` | Check that the worker is running: `.\docker\docker.ps1 logs worker` |
| Port already in use | Use the existing service or stop your earlier instance; the scripts also accept `-Port` |
| Upload succeeded but experiment has no labeled cases | Open the benchmark, add questions/references/relevant IDs, save the new version, and select that version when launching |
| No RAGAS scores in an offline result | Expected: offline proxies and RAGAS scores are separate; enable the judge for a supported live/external evaluation |
| PDF needs OCR or an Office parser is missing | Inspect the extraction error; preprocess scanned files or install `requirements.txt` into the server's `.venv` |

## Code map

```text
observatory/
  client.py             Framework-independent Python integration client
  tracing.py            Application tracing SDK
  application_traces.py Trace contract shared by the SDK and API
  api/                  FastAPI app: routes, schemas, local request checks, dashboard files
  services/             Document ingestion, chat, dataset imports, evaluation requests
  worker/               Background worker process
  evaluation/           Benchmarks, experiments, external evaluation, metrics
    runs.py             Scoring, summaries, MLflow logging and reports shared by evaluators
  rag/                  Parsing, OCR, chunking, TF-IDF / BM25 / RRF
  llm/                  Ollama/OpenAI chat, embeddings and vision, RAGAS judge
  storage/              PostgreSQL schema, users, runs, jobs, traces and documents
  static/               Browser assets (the React app is built from frontend/)
frontend/         React and TypeScript dashboard source
examples/         Labeled benchmark and runnable integration adapter
tests/            Numerical, parser, pipeline and HTTP integration tests
docs/             Integration, scalability and interview guides
start-dashboard.ps1  Start Observatory and its worker with the project environment
requirements.txt     All dependencies, grouped by purpose
docker/              Dockerfile, Compose files and PowerShell wrapper
```
