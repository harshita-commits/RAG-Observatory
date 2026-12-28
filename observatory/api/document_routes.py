"""Document chat endpoints: collections, uploads and streamed answers."""

import json
from itertools import chain
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request, UploadFile
from fastapi.responses import StreamingResponse

from ..limits import MAX_FILE_BYTES
from ..services.chat import chat
from ..services.ingestion import add_document
from ..storage.documents import DocumentStore
from . import schemas
from .dependencies import JobsDep, StoreDep
from .routes import Limit, Offset
from .security import require_token

router = APIRouter(
    tags=["document chat"], responses={"4XX": {"model": schemas.ErrorResponse}, 503: {"model": schemas.ErrorResponse}}
)
write = APIRouter(dependencies=[Depends(require_token)])


def get_documents(request: Request) -> DocumentStore:
    return request.app.state.documents


DocumentsDep = Annotated[DocumentStore, Depends(get_documents)]


@router.get("/collections")
def list_collections(documents: DocumentsDep) -> list[schemas.Collection]:
    return documents.collections()


@write.post("/collections", status_code=201)
def create_collection(body: schemas.CollectionRequest, documents: DocumentsDep) -> schemas.Collection:
    return documents.create_collection(body.name)


@write.delete("/collections/{collection_id}", status_code=204)
def delete_collection(collection_id: str, documents: DocumentsDep) -> None:
    """Delete a collection with its documents and stored files."""
    documents.delete_collection(collection_id)


@router.get("/collections/{collection_id}/documents")
def list_documents(collection_id: str, documents: DocumentsDep) -> list[schemas.StoredDocument]:
    return documents.documents(collection_id)


@write.post("/collections/{collection_id}/documents", status_code=202)
def upload_document(
    collection_id: str,
    file: UploadFile,
    documents: DocumentsDep,
    jobs: JobsDep,
    vision: Annotated[bool, Form(description="Also describe diagrams and read tables from images; slow")] = False,
) -> schemas.StoredDocument:
    """Queue a file for ingestion. Follow progress at `/jobs/{job_id}`; scanned pages are read with OCR."""
    return add_document(documents, jobs, collection_id, file.filename or "", file.file.read(MAX_FILE_BYTES + 1), vision)


@router.get("/documents/{document_id}")
def get_document(document_id: str, documents: DocumentsDep) -> schemas.StoredDocument:
    return documents.document(document_id)


@router.get("/documents/{document_id}/chunks")
def list_document_chunks(
    document_id: str, documents: DocumentsDep, limit: Limit = 100, offset: Offset = 0
) -> list[schemas.StoredChunk]:
    """Inspect indexed text and citations without returning embedding vectors."""
    return documents.document_chunks(document_id, limit, offset)


@write.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str, documents: DocumentsDep) -> None:
    documents.delete_document(document_id)


@write.post(
    "/collections/{collection_id}/chat",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
def ask(collection_id: str, body: schemas.ChatRequest, store: StoreDep, documents: DocumentsDep):
    """Stream an answer as server-sent events: `sources`, `token`..., then `done` or `error`."""
    history = [turn.model_dump() for turn in body.history]
    events = chat(store, documents, collection_id, body.question, history, body.top_k)
    # Retrieval happens before the first event, so its failures still produce an error status.
    first = next(events)
    lines = (f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in chain([first], events))
    return StreamingResponse(lines, media_type="text/event-stream")


router.include_router(write)
