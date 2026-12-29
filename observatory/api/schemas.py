"""Request and response shapes. Cross-field rules live in the evaluation package."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..limits import MAX_CONTENT_CHARS, Split, Strategy


class RequestModel(BaseModel):
    model_config = ConfigDict(strict=True)

    def payload(self):
        """Exactly what the caller sent, so content hashes and defaults stay in one place."""
        return self.model_dump(exclude_unset=True)


class OpenRequestModel(RequestModel):
    """Keeps caller-defined metadata such as source or page."""

    model_config = ConfigDict(strict=True, extra="allow")


class Document(OpenRequestModel):
    id: str
    text: str


class Case(OpenRequestModel):
    id: str
    question: str
    reference: str
    slice: str
    split: Split
    relevant_ids: list[str] = Field(description="Gold document IDs; [] means unanswerable")


class DatasetRequest(OpenRequestModel):
    name: str
    documents: list[Document]
    cases: list[Case]


class UploadedFile(RequestModel):
    name: str
    content_base64: str


class UploadRequest(RequestModel):
    name: str = "Imported documents"
    files: list[UploadedFile]
    chunk_words: int = 300
    overlap_words: int = 50


class ExperimentRequest(RequestModel):
    dataset_id: str
    strategy: Strategy = "bm25"
    top_k: int = 3
    split: Split = "dev"
    mode: Literal["offline", "live"] = "offline"
    ragas: bool = False
    mlflow: bool = False


class Context(OpenRequestModel):
    id: str
    text: str


class Prediction(OpenRequestModel):
    case_id: str
    response: str
    contexts: list[Context]
    latency_ms: float | None = None


class EvaluationRecord(Prediction):
    question: str
    reference: str
    slice: str
    relevant_ids: list[str] = Field(description="Gold document IDs; [] means unanswerable")


class ExternalRequest(RequestModel):
    project: str
    pipeline_config: dict[str, Any] = {}
    ragas: bool = False
    mlflow: bool = False


class EvaluationRequest(ExternalRequest):
    records: list[EvaluationRecord]


class PredictionRequest(ExternalRequest):
    dataset_id: str
    split: Split = "test"
    predictions: list[Prediction]


class ApplicationTraceRequest(OpenRequestModel):
    version: Literal[1]
    id: str
    project: str
    name: str
    started_at: str
    duration_ms: float
    status: Literal["OK", "ERROR"]
    truncated: bool
    spans: list[dict[str, Any]]


class CollectionRequest(RequestModel):
    name: str = Field(min_length=1, max_length=120, pattern=r"\S")


class ChatTurn(RequestModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_CONTENT_CHARS)


class ChatRequest(RequestModel):
    question: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    history: list[ChatTurn] = Field(default=[], max_length=20, description="Earlier turns, oldest first")
    top_k: int = Field(default=5, ge=1, le=20)


class SignInRequest(RequestModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=1000)


class ApiKeyRequest(RequestModel):
    name: str = Field(min_length=1, max_length=120, pattern=r"\S")


class ApiKey(BaseModel):
    id: str
    name: str
    created_at: datetime


class NewApiKey(BaseModel):
    id: str
    name: str
    key: str


class ErrorDetail(BaseModel):
    field: str
    message: str


class ErrorResponse(BaseModel):
    error: str
    details: list[ErrorDetail] | None = None


class Identifier(BaseModel):
    id: str


class UploadResponse(Identifier):
    benchmark: dict[str, Any]


class DatasetSummary(BaseModel):
    id: str
    name: str
    documents: int
    cases: int
    splits: dict[Split, int]


class Question(BaseModel):
    id: str
    question: str


class DatasetQuestions(BaseModel):
    dataset_id: str
    split: Split
    cases: list[Question]


class Job(BaseModel):
    id: str
    status: Literal["QUEUED", "RUNNING", "COMPLETE", "FAILED", "CANCELLED"]
    created_at: datetime
    progress: int
    total: int
    run_id: str | None
    error: str | None
    gates: dict[str, Any] | None


class Collection(BaseModel):
    id: str
    name: str
    created_at: datetime
    documents: int


class StoredDocument(BaseModel):
    id: str
    collection_id: str
    name: str
    sha256: str
    vision: bool
    status: Literal["QUEUED", "PROCESSING", "READY", "FAILED"]
    error: str | None
    job_id: str | None
    created_at: datetime
    chunks: int


class StoredChunk(BaseModel):
    id: int
    kind: Literal["text", "table", "image"]
    citation: str
    text: str


class ApplicationTraceSummary(BaseModel):
    id: str
    project: str
    name: str
    started_at: datetime
    duration_ms: float
    status: Literal["OK", "ERROR"]
    user: str | None
    question: str | None
    model: str | None
    ttft_ms: float | None
    input_tokens: int | None
    output_tokens: int | None


class TraceStatistics(BaseModel):
    """Times and scores cover successful requests; null means no trace recorded the value."""

    requests: int
    errors: int
    duration_p50_ms: float | None
    duration_p95_ms: float | None
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    ttft_requests: int
    search_p50_ms: float | None
    answer_p50_ms: float | None
    tokens_per_second: float | None
    match_score: float | None
    input_tokens: int
    output_tokens: int
    token_requests: int = Field(description="Requests that reported tokens")
    finished: int = Field(description="Requests that reported why the model stopped")
    cut_off: int
    answers: int = Field(description="Document chat answers checked for sources")
    unknown: int
    uncited: int


class TraceGroup(TraceStatistics):
    key: str


class TraceMetrics(BaseModel):
    first_day: str
    since: datetime
    total: TraceStatistics
    days: list[TraceGroup]
    projects: list[TraceGroup]
    models: list[TraceGroup]
    error_types: list[TraceGroup]
    users: list[TraceGroup] | None = Field(description="Admins only")
