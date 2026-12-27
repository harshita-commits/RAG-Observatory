"""Collections, documents and their embedded chunks in PostgreSQL with pgvector."""

import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from ..errors import ConflictError, NotFoundError, UnavailableError
from ..llm.client import EMBEDDING_DIMENSIONS

LOCAL_DSN = "postgresql://rag_observatory:rag_observatory@127.0.0.1:5433/rag_observatory"
# Search is exact within one collection. An approximate index would filter by
# collection after searching, which can return too few chunks.
SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS collections (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL REFERENCES collections ON DELETE CASCADE,
    name TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    vision BOOLEAN NOT NULL,
    status TEXT NOT NULL DEFAULT 'QUEUED',
    error TEXT,
    job_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (collection_id, sha256)
);
CREATE TABLE IF NOT EXISTS chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents ON DELETE CASCADE,
    kind TEXT NOT NULL,
    citation TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding vector({EMBEDDING_DIMENSIONS}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);
UPDATE documents SET status = 'FAILED', error = 'The server stopped during ingestion; upload the file again'
WHERE status = 'PROCESSING';
"""
DOCUMENT = """
SELECT d.id, d.collection_id, d.name, d.vision, d.status, d.error, d.job_id, d.created_at,
       (SELECT count(*) FROM chunks WHERE document_id = d.id) AS chunks
FROM documents d
"""


class DocumentStore:
    """Connects on first use, so the rest of the application runs without PostgreSQL."""

    def __init__(self, dsn, files):
        self.dsn = dsn
        self.files = Path(files)
        self._ready = False
        self._lock = threading.Lock()

    @contextmanager
    def connect(self):
        import psycopg
        from psycopg.rows import dict_row

        try:
            connection = psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5)
        except psycopg.OperationalError as exc:
            raise UnavailableError(
                "The document database is unavailable; start PostgreSQL and check DATABASE_URL"
            ) from exc
        with connection:
            with self._lock:
                if not self._ready:
                    connection.execute(SCHEMA)
                    connection.commit()
                    self._ready = True
            yield connection

    def path(self, document):
        return self.files / (document["id"] + Path(document["name"]).suffix.lower())

    @staticmethod
    def _require_collection_in(db, collection_id):
        if not db.execute("SELECT 1 FROM collections WHERE id = %s", (collection_id,)).fetchone():
            raise NotFoundError("Collection not found")

    @staticmethod
    def _document_in(db, document_id):
        row = db.execute(DOCUMENT + "WHERE d.id = %s", (document_id,)).fetchone()
        if not row:
            raise NotFoundError("Document not found")
        return row

    def create_collection(self, name):
        with self.connect() as db:
            row = db.execute(
                "INSERT INTO collections (id, name) VALUES (%s, %s) ON CONFLICT DO NOTHING RETURNING id, name, created_at",
                (uuid.uuid4().hex, name),
            ).fetchone()
        if not row:
            raise ConflictError(f"A collection named {name} already exists")
        return {**row, "documents": 0}

    def collections(self):
        with self.connect() as db:
            return db.execute(
                "SELECT c.id, c.name, c.created_at, count(d.id) AS documents "
                "FROM collections c LEFT JOIN documents d ON d.collection_id = c.id GROUP BY c.id ORDER BY c.name"
            ).fetchall()

    def require_collection(self, collection_id):
        with self.connect() as db:
            self._require_collection_in(db, collection_id)

    def delete_collection(self, collection_id):
        with self.connect() as db:
            self._require_collection_in(db, collection_id)
            documents = db.execute(
                "SELECT id, name FROM documents WHERE collection_id = %s", (collection_id,)
            ).fetchall()
            db.execute("DELETE FROM collections WHERE id = %s", (collection_id,))
        for document in documents:
            self.path(document).unlink(missing_ok=True)

    def create_document(self, collection_id, name, sha256, vision):
        """Add a queued document; identical content is rejected unless its last attempt failed."""
        with self.connect() as db:
            self._require_collection_in(db, collection_id)
            db.execute(
                "DELETE FROM documents WHERE collection_id = %s AND sha256 = %s AND status = 'FAILED'",
                (collection_id, sha256),
            )
            row = db.execute(
                "INSERT INTO documents (id, collection_id, name, sha256, vision) VALUES (%s, %s, %s, %s, %s) "
                "ON CONFLICT DO NOTHING RETURNING id",
                (uuid.uuid4().hex, collection_id, name, sha256, vision),
            ).fetchone()
            if not row:
                raise ConflictError("This file is already in the collection")
            return self._document_in(db, row["id"])

    def documents(self, collection_id):
        with self.connect() as db:
            self._require_collection_in(db, collection_id)
            return db.execute(
                DOCUMENT + "WHERE d.collection_id = %s ORDER BY d.created_at", (collection_id,)
            ).fetchall()

    def document(self, document_id):
        with self.connect() as db:
            return self._document_in(db, document_id)

    def set_job(self, document_id, job_id):
        with self.connect() as db:
            db.execute("UPDATE documents SET job_id = %s WHERE id = %s", (job_id, document_id))

    def set_status(self, document_id, status, error=None):
        with self.connect() as db:
            db.execute("UPDATE documents SET status = %s, error = %s WHERE id = %s", (status, error, document_id))

    def delete_document(self, document_id):
        with self.connect() as db:
            document = db.execute("DELETE FROM documents WHERE id = %s RETURNING id, name", (document_id,)).fetchone()
        if not document:
            raise NotFoundError("Document not found")
        self.path(document).unlink(missing_ok=True)

    def save_chunks(self, document_id, chunks, vectors, model):
        """Store every chunk and mark the document ready in one transaction."""
        rows = [
            (document_id, chunk["kind"], chunk["citation"], chunk["text"], model, vector)
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        with self.connect() as db:
            with db.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO chunks (document_id, kind, citation, text, embedding_model, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s::vector)",
                    rows,
                )
            db.execute("UPDATE documents SET status = 'READY' WHERE id = %s", (document_id,))

    def search(self, collection_id, vector, model, limit):
        with self.connect() as db:
            return db.execute(
                "SELECT c.id, c.document_id, d.name AS source, c.kind, c.citation, c.text, "
                "1 - (c.embedding <=> %s::vector) AS score "
                "FROM chunks c JOIN documents d ON d.id = c.document_id "
                "WHERE d.collection_id = %s AND c.embedding_model = %s ORDER BY score DESC, c.id LIMIT %s",
                (vector, collection_id, model, limit),
            ).fetchall()
