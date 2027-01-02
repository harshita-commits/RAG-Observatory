"""Collections, documents and their embedded chunks in PostgreSQL with pgvector."""

import uuid
from pathlib import Path

from ..errors import ConflictError, NotFoundError
from ..rag.references import STATEMENT_BOOST, mention_pattern, reference_boost, states_claim

REFERENCE_CANDIDATES = 200
DOCUMENT = """
SELECT d.id, d.collection_id, d.name, d.sha256, d.vision, d.status, d.error, d.job_id, d.created_at,
       (SELECT count(*) FROM chunks WHERE document_id = d.id) AS chunks
FROM documents d
"""


class DocumentStore:
    def __init__(self, database, files):
        self.connect = database.connect
        self.files = Path(files)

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

    def document_chunks(self, document_id, limit=100, offset=0):
        with self.connect() as db:
            self._document_in(db, document_id)
            return db.execute(
                "SELECT id, kind, citation, text FROM chunks WHERE document_id = %s ORDER BY id LIMIT %s OFFSET %s",
                (document_id, limit, offset),
            ).fetchall()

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
            # A retried job may have stored chunks before it was interrupted.
            db.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
            with db.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO chunks (document_id, kind, citation, text, embedding_model, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s::vector)",
                    rows,
                )
            db.execute("UPDATE documents SET status = 'READY' WHERE id = %s", (document_id,))

    def search(self, collection_id, vector, model, limit, references=frozenset()):
        """Return the closest chunks; those naming a requested figure, table or claim rank first.

        Search is exact within one collection. An approximate index would filter by
        collection after searching, which can return too few chunks.
        """
        select = (
            "SELECT c.id, c.document_id, d.name AS source, c.kind, c.citation, c.text, "
            "1 - (c.embedding <=> %s::vector) AS score "
            "FROM chunks c JOIN documents d ON d.id = c.document_id "
            "WHERE d.collection_id = %s AND c.embedding_model = %s "
        )
        order = "ORDER BY score DESC, c.id LIMIT %s"
        with self.connect() as db:
            chunks = db.execute(select + order, (vector, collection_id, model, limit)).fetchall()
            if not references:
                return chunks
            chunks += db.execute(
                select + "AND c.text ~* %s " + order,
                (vector, collection_id, model, mention_pattern(references), REFERENCE_CANDIDATES),
            ).fetchall()
            boosts = {c["id"]: reference_boost(c["text"], references) for c in chunks}
            # Preserve the text following an opening, even across pages or gaps in chunk IDs.
            openings = [c["id"] for c in chunks if c["kind"] == "text" and states_claim(c["text"], references)]
            following = db.execute(
                select + "AND c.id IN (SELECT next.id FROM chunks o CROSS JOIN LATERAL "
                "(SELECT n.id FROM chunks n WHERE n.document_id = o.document_id AND n.kind = 'text' "
                "AND n.id > o.id ORDER BY n.id LIMIT %s) next WHERE o.id = ANY(%s)) " + order,
                (vector, collection_id, model, max(limit - 1, 0), openings, REFERENCE_CANDIDATES),
            ).fetchall()
        boosts.update({c["id"]: STATEMENT_BOOST for c in following})
        unique = {c["id"]: c for c in chunks + following}.values()
        opening_ids, following_ids = set(openings), {c["id"] for c in following}

        def rank(chunk):
            if chunk["id"] in opening_ids:
                return (0, -chunk["score"], chunk["id"])
            if chunk["id"] in following_ids:
                return (1, chunk["id"], 0)
            return (2, -chunk["score"] - boosts[chunk["id"]], chunk["id"])

        return sorted(unique, key=rank)[:limit]
