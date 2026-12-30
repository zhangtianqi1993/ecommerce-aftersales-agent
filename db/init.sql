CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS policy_clauses (
    clause_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    tags TEXT[] NOT NULL DEFAULT '{}',
    embedding vector(384) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_policy_embedding
ON policy_clauses USING hnsw (embedding vector_cosine_ops);
