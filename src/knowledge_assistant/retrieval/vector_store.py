import numpy as np

import psycopg

from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from knowledge_assistant.ingestion.chunking import Chunk


class VectorStore:
    def __init__(self, database_url: str):
        self.database_url = database_url

    def add_chunks(
            self,
            chunks: list[Chunk],
            embeddings: np.ndarray,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks must have same length")

        with psycopg.connect(self.database_url) as conn:
            register_vector(conn)

            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO document_chunks (
                        content,
                        source,
                        chunk_index,
                        metadata,
                        embedding
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (source, chunk_index)
                    DO UPDATE SET
                        content = EXCLUDED.content,
                        metadata = EXCLUDED.metadata,
                        embedding = EXCLUDED.embedding
                    """,
                    [
                        (
                            chunk.content,
                            chunk.source,
                            chunk.chunk_index,
                            Jsonb(chunk.metadata),
                            embedding,
                        )
                        for chunk, embedding in zip(chunks, embeddings)
                    ],
                )
    def search(
            self,
            query_vector: np.ndarray,
            top_k: int = 5,
            allowed_sources: list[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        with psycopg.connect(self.database_url) as conn:
            register_vector(conn)

            with conn.cursor() as cur:
                source_filter = ""
                params: tuple = (query_vector, query_vector, top_k)
                if allowed_sources:
                    # Фильтруем документы до поиска ближайших векторов.
                    source_filter = """
                    WHERE source = ANY(%s)
                       OR split_part(replace(source, E'\\\\', '/'), '/', -1) = ANY(%s)
                    """
                    params = (
                        allowed_sources,
                        allowed_sources,
                        query_vector,
                        query_vector,
                        top_k,
                    )
                cur.execute(
                    f"""
                    SELECT
                        content,
                        source,
                        chunk_index,
                        metadata,
                        1 - (embedding <=> %s) AS similarity
                    FROM document_chunks
                    {source_filter}
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                    params,
                )
                rows = cur.fetchall()

        return [
            (
                Chunk(
                    content=row[0],
                    source=row[1],
                    chunk_index=row[2],
                    metadata=row[3],
                ),
                float(row[4])
            )
            for row in rows
        ]
    def delete_source(self, source: str) -> None:
        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM document_chunks
                    WHERE source = %s
                    """,
                    (source,),
                )

    def replace_source(
            self,
            source: str,
            chunks: list[Chunk],
            embeddings: np.ndarray,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks must have same length")

        if any(chunk.source != source for chunk in chunks):
            raise ValueError("Chunks must have same source")

        with psycopg.connect(self.database_url) as conn:
            register_vector(conn)

            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM document_chunks
                    WHERE source = %s
                    """,
                    (source,),
                )

                cur.executemany(
                    """
                INSERT INTO document_chunks (
                    content,
                    source,
                    chunk_index,
                    metadata,
                    embedding
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (
                        chunk.content,
                        chunk.source,
                        chunk.chunk_index,
                        Jsonb(chunk.metadata),
                        embedding,
                    )
                    for chunk, embedding in zip(chunks, embeddings)
                ],
            )


    def replace_all(self, chunks: list[Chunk], embeddings: np.ndarray ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks must have same length")

        if not chunks:
            raise ValueError("Cannot replace database with empty dataset")

        with psycopg.connect(self.database_url) as conn:
            register_vector(conn)

            with conn.cursor() as cur:
                cur.execute("DELETE FROM document_chunks")

                cur.executemany(
                """
                INSERT INTO document_chunks (
                    content, source, chunk_index, metadata, embedding
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (
                        chunk.content,
                        chunk.source,
                        chunk.chunk_index,
                        Jsonb(chunk.metadata),
                        embedding,
                    )
                    for chunk, embedding in zip(chunks, embeddings)
                ],
            )

    def get_document_hashes(self) -> dict[str, str]:
        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT source, content_hash
                    FROM indexed_documents
                    """
                )

                rows = cur.fetchall()

        return {
            source: content_hash
            for source, content_hash in rows
        }


    def update_document_record(self, source: str, content_hash: str, chunk_count: int,) -> None:
        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                """
                INSERT INTO indexed_documents (
                    source,
                    content_hash,
                    chunk_count
                )
                VALUES (%s, %s, %s)
                ON CONFLICT (source)
                DO UPDATE SET
                    content_hash = EXCLUDED.content_hash,
                    chunk_count = EXCLUDED.chunk_count,
                    indexed_at = NOW()
                """,
                (source, content_hash, chunk_count),
            )

    def replace_source_with_hash(
            self,
            source: str,
            content_hash: str,
            chunks: list[Chunk],
            embeddings: np.ndarray,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count mismatch")

        if not chunks:
            raise ValueError("Cannot replace source with empty chunks")

        if any(chunk.source != source for chunk in chunks):
            raise ValueError("All chunks must belong to the specified source")

        with psycopg.connect(self.database_url) as connection:
            register_vector(connection)

            with connection.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM document_chunks WHERE source = %s",
                    (source,),
                )

                cursor.executemany(
                    """
                    INSERT INTO document_chunks (
                        content, source, chunk_index, metadata, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            chunk.content,
                            chunk.source,
                            chunk.chunk_index,
                            Jsonb(chunk.metadata),
                            embedding,
                        )
                        for chunk, embedding in zip(chunks, embeddings)
                    ],
                )

                cursor.execute(
                    """
                    INSERT INTO indexed_documents (
                        source, content_hash, chunk_count
                    )
                    VALUES (%s, %s, %s)
                    ON CONFLICT (source)
                    DO UPDATE SET
                        content_hash = EXCLUDED.content_hash,
                        chunk_count = EXCLUDED.chunk_count,
                        indexed_at = NOW()
                    """,
                    (source, content_hash, len(chunks)),
                )

    def remove_documents(self, source: str) -> None:
        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM document_chunks WHERE source = %s",
                    (source,),
                )

                cur.execute(
                    "DELETE FROM indexed_documents WHERE source = %s",
                    (source,),
                )
