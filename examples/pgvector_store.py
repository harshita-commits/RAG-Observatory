import hashlib
import json
from contextlib import contextmanager


class RagChunkStore:
    def __init__(self, dsn):
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as exc:
            raise RuntimeError(
                "Install 'psycopg[binary]' and 'pgvector' before using pgvector"
            ) from exc
        self.dsn = dsn
        self.psycopg = psycopg
        self.register_vector = register_vector

    @contextmanager
    def connection(self):
        connection = self.psycopg.connect(self.dsn)
        try:
            self.register_vector(connection)
            yield connection
        finally:
            connection.close()

    def initialize(self):
        setup_connection = self.psycopg.connect(self.dsn)
        try:
            with setup_connection.cursor() as cursor:
                cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            setup_connection.commit()
        finally:
            setup_connection.close()

        with self.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS rag_chunks (
                        id TEXT PRIMARY KEY,
                        corpus_id TEXT NOT NULL,
                        embedding_model TEXT NOT NULL,
                        chunk_text TEXT NOT NULL,
                        citation TEXT NOT NULL,
                        source TEXT,
                        kind TEXT,
                        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                        embedding vector(768) NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS rag_chunks_embedding_idx
                    ON rag_chunks USING hnsw (embedding vector_cosine_ops)
                    """
                )
                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS rag_chunks_corpus_model_idx
                    ON rag_chunks (corpus_id, embedding_model)
                    """
                )
            connection.commit()

    @staticmethod
    def corpus_id(chunks, embedding_model):
        payload = json.dumps(
            [embedding_model, *[chunk["text"] for chunk in chunks]],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def chunk_id(chunk, embedding_model):
        payload = json.dumps(
            {
                "embedding_model": embedding_model,
                "source": chunk.get("source", ""),
                "citation": chunk.get("citation", ""),
                "text": chunk["text"],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def sync(self, chunks, vectors, embedding_model, corpus_id):
        if len(chunks) != len(vectors):
            raise ValueError("Chunks and vectors must contain the same number of rows")

        rows = [
            (
                self.chunk_id(chunk, embedding_model),
                corpus_id,
                embedding_model,
                chunk["text"],
                chunk.get("citation", ""),
                chunk.get("source"),
                chunk.get("kind"),
                json.dumps(chunk, ensure_ascii=False),
                vector.tolist(),
            )
            for chunk, vector in zip(chunks, vectors)
        ]

        with self.connection() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO rag_chunks (
                        id, corpus_id, embedding_model, chunk_text, citation,
                        source, kind, metadata, embedding
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)
                    ON CONFLICT (id) DO UPDATE SET
                        corpus_id = EXCLUDED.corpus_id,
                        embedding_model = EXCLUDED.embedding_model,
                        chunk_text = EXCLUDED.chunk_text,
                        citation = EXCLUDED.citation,
                        source = EXCLUDED.source,
                        kind = EXCLUDED.kind,
                        metadata = EXCLUDED.metadata,
                        embedding = EXCLUDED.embedding,
                        updated_at = NOW()
                    """,
                    rows,
                )
                ids = [row[0] for row in rows]
                cursor.execute(
                    """
                    DELETE FROM rag_chunks
                    WHERE corpus_id = %s
                      AND embedding_model = %s
                      AND NOT (id = ANY(%s))
                    """,
                    (corpus_id, embedding_model, ids),
                )
            connection.commit()
        return len(rows)

    def count(self, corpus_id, embedding_model):
        with self.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT COUNT(*)
                    FROM rag_chunks
                    WHERE corpus_id = %s AND embedding_model = %s
                    """,
                    (corpus_id, embedding_model),
                )
                return cursor.fetchone()[0]

    def retrieve(self, query_vector, corpus_id, embedding_model, k=5):
        with self.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT metadata, citation, source, kind,
                           1 - (embedding <=> %s::vector) AS score
                    FROM rag_chunks
                    WHERE corpus_id = %s AND embedding_model = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (
                        query_vector.tolist(),
                        corpus_id,
                        embedding_model,
                        query_vector.tolist(),
                        k,
                    ),
                )
                return [
                    {
                        **row[0],
                        "citation": row[1],
                        "source": row[2],
                        "kind": row[3],
                        "score": float(row[4]),
                    }
                    for row in cursor.fetchall()
                ]
