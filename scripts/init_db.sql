
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,

    content TEXT NOT NULL,

    source TEXT NOT NULL,

    chunk_index INTEGER NOT NULL,

    metadata JSONB DEFAULT '{}'::jsonb,

    embedding VECTOR(384) NOT NULL,

    created_at TIMESTAMPTZ DEFAULT NOW(),

    UNIQUE (source, chunk_index)
);

CREATE TABLE IF NOT EXISTS indexed_documents (
    source TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    indexed_at TIMESTAMPTZ DEFAULT NOW()
);
