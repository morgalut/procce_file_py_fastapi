CREATE EXTENSION IF NOT EXISTS vector;

-- One row per uploaded file
CREATE TABLE IF NOT EXISTS files (
  id              UUID PRIMARY KEY,
  filename        TEXT NOT NULL,
  mime_type       TEXT,
  size_bytes      BIGINT,
  sha256          TEXT UNIQUE,
  created_at      TIMESTAMPTZ DEFAULT now(),
  rating          REAL DEFAULT 0,
  rating_reason   JSONB DEFAULT '{}'::jsonb,
  meta            JSONB DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS files_sha256_idx ON files (sha256);

-- One row per chunk
CREATE TABLE IF NOT EXISTS chunks (
  id              UUID PRIMARY KEY,
  file_id         UUID REFERENCES files(id) ON DELETE CASCADE,
  chunk_index     INT NOT NULL,
  text            TEXT NOT NULL,
  meta            JSONB DEFAULT '{}'::jsonb,
  created_at      TIMESTAMPTZ DEFAULT now()
);

-- fast resume / ordered reads
CREATE INDEX IF NOT EXISTS chunks_file_idx ON chunks (file_id);
CREATE INDEX IF NOT EXISTS chunks_file_chunkindex_idx ON chunks (file_id, chunk_index);

-- Dense vectors (regular)
CREATE TABLE IF NOT EXISTS chunk_dense_vectors (
  chunk_id        UUID PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  embedding       vector(1536),
  model           TEXT NOT NULL,
  norm            REAL,
  created_at      TIMESTAMPTZ DEFAULT now()
);

-- Compressed vectors
CREATE TABLE IF NOT EXISTS chunk_compressed_vectors (
  chunk_id        UUID PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  scheme          TEXT NOT NULL,
  codebook_id     TEXT,
  bytes           BYTEA NOT NULL,
  model           TEXT NOT NULL,
  created_at      TIMESTAMPTZ DEFAULT now()
);

-- Sparse representation (Postgres full-text)
ALTER TABLE chunks
  ADD COLUMN IF NOT EXISTS tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple', coalesce(text,''))) STORED;

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (tsv);

-- SPLADE sparse weights
CREATE TABLE IF NOT EXISTS chunk_splade_vectors (
  chunk_id    UUID PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  model       TEXT NOT NULL,
  weights     JSONB NOT NULL,
  created_at  TIMESTAMPTZ DEFAULT now()
);

-- Timings per file + stage
CREATE TABLE IF NOT EXISTS processing_timings (
  id          BIGSERIAL PRIMARY KEY,
  file_id     UUID REFERENCES files(id) ON DELETE CASCADE,
  stage       TEXT NOT NULL,
  duration_ms INT NOT NULL,
  created_at  TIMESTAMPTZ DEFAULT now(),
  meta        JSONB DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS processing_timings_file_stage_idx ON processing_timings (file_id, stage);
