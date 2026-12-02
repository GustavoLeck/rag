-- Schema do RAG. Placeholders substituídos em db.py: $dim (dimensão do vetor) e $ts (config de full-text).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_config (
    key   text PRIMARY KEY,
    value text NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id           bigserial PRIMARY KEY,
    collection   text        NOT NULL,
    source       text        NOT NULL,
    title        text,
    mime_type    text,
    content_hash text        NOT NULL,
    size_bytes   bigint,
    metadata     jsonb       NOT NULL DEFAULT '{}'::jsonb,
    status       text        NOT NULL DEFAULT 'pendente'
                             CHECK (status IN ('pendente', 'pronto', 'erro')),
    error        text,
    chunk_count  integer     NOT NULL DEFAULT 0,
    created_at   timestamptz NOT NULL DEFAULT now(),
    updated_at   timestamptz NOT NULL DEFAULT now(),
    UNIQUE (collection, source)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    document_id bigint      NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    collection  text        NOT NULL,
    chunk_index integer     NOT NULL,
    heading     text,
    content     text        NOT NULL,
    embedding   vector($dim),
    embedded_at timestamptz,
    tsv         tsvector GENERATED ALWAYS AS (
                    to_tsvector('$ts', coalesce(heading, '') || ' ' || content)
                ) STORED,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_collection_idx ON chunks (collection);
CREATE INDEX IF NOT EXISTS chunks_pending_idx ON chunks (id) WHERE embedding IS NULL;
CREATE INDEX IF NOT EXISTS documents_collection_status_idx ON documents (collection, status);

-- Histórico das conversas do agente (append-only: cada turno é gravado como a API devolveu).
CREATE TABLE IF NOT EXISTS conversations (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    collection text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

-- Provedor do LLM da conversa (o formato das mensagens gravadas depende dele).
ALTER TABLE conversations ADD COLUMN IF NOT EXISTS provider text NOT NULL DEFAULT 'anthropic';

CREATE TABLE IF NOT EXISTS conversation_messages (
    conversation_id uuid        NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    seq             integer     NOT NULL,
    role            text        NOT NULL,
    content         jsonb       NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (conversation_id, seq)
);
