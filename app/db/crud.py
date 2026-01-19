# repo/app/db/crud.py
from __future__ import annotations
import json
import uuid
from typing import Any

from sqlalchemy import text as sql
from sqlalchemy.exc import SQLAlchemyError, IntegrityError
from sqlalchemy.orm import Session

from .models import File as FileRow, Chunk as ChunkRow, CompressedVec, Timing

# Tune batch size for big ingests (5000+)
DB_BATCH_SIZE = 500


# =========================
# Files
# =========================
def get_file_by_sha(db: Session, sha256: str) -> FileRow | None:
    return db.query(FileRow).filter(FileRow.sha256 == sha256).first()


def create_file(
    db: Session,
    file_id: uuid.UUID,
    filename: str,
    mime_type: str | None,
    size_bytes: int,
    sha256: str,
    meta: dict[str, Any],
) -> None:
    try:
        db.add(
            FileRow(
                id=file_id,
                filename=filename,
                mime_type=mime_type,
                size_bytes=size_bytes,
                sha256=sha256,
                meta=meta,
            )
        )
        db.commit()
    except IntegrityError:
        db.rollback()
        raise
    except SQLAlchemyError:
        db.rollback()
        raise


def update_file_rating(db: Session, file_id: uuid.UUID, rating: float, rating_reason: dict[str, Any]) -> None:
    try:
        db.execute(
            sql("UPDATE files SET rating=:r, rating_reason=CAST(:rr AS jsonb) WHERE id=:fid"),
            {"r": rating, "rr": json.dumps(rating_reason), "fid": file_id},
        )
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise



def get_file_rating(db: Session, file_id: uuid.UUID) -> float | None:
    row = db.execute(
        sql("SELECT rating FROM files WHERE id=:fid"),
        {"fid": file_id},
    ).first()
    if not row:
        return None
    return row[0]


# =========================
# Timings
# =========================
def add_timing(db: Session, file_id: uuid.UUID, stage: str, duration_ms: int, meta: dict[str, Any]) -> None:
    try:
        db.add(Timing(file_id=file_id, stage=stage, duration_ms=duration_ms, meta=meta))
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise


# =========================
# Chunks
# =========================
def insert_chunks(
    db: Session,
    file_id: uuid.UUID,
    chunks: list[tuple[str, dict[str, Any]]],
) -> list[uuid.UUID]:
    chunk_ids: list[uuid.UUID] = []
    try:
        for idx, (txt, meta) in enumerate(chunks):
            cid = uuid.uuid4()
            chunk_ids.append(cid)
            db.add(
                ChunkRow(
                    id=cid,
                    file_id=file_id,
                    chunk_index=idx,
                    text=txt,
                    meta=meta,
                )
            )
        db.commit()
        return chunk_ids
    except SQLAlchemyError:
        db.rollback()
        raise


def get_file_chunk_texts(db: Session, file_id: uuid.UUID, limit: int) -> list[tuple[uuid.UUID, str]]:
    rows = db.execute(
        sql(
            """
            SELECT id, text
            FROM chunks
            WHERE file_id=:fid
            ORDER BY chunk_index ASC
            LIMIT :lim
            """
        ),
        {"fid": file_id, "lim": limit},
    ).fetchall()
    return [(r[0], r[1]) for r in rows]


# =========================
# Dense vectors (pgvector)
# =========================
def insert_dense_vectors(
    db: Session,
    chunk_ids: list[uuid.UUID],
    embeddings_as_pgvector_str: list[str],
    norms: list[float],
    model: str,
) -> None:
    """
    Insert-only. Will fail if already exists.
    """
    if not (len(chunk_ids) == len(embeddings_as_pgvector_str) == len(norms)):
        raise ValueError("insert_dense_vectors: input lists must have same length")

    try:
        for i, (cid, emb_str, norm) in enumerate(zip(chunk_ids, embeddings_as_pgvector_str, norms), start=1):
            db.execute(
                sql(
                    """
                    INSERT INTO chunk_dense_vectors (chunk_id, embedding, model, norm)
                    VALUES (:cid, CAST(:emb AS vector), :model, :norm)
                    """
                ),
                {"cid": cid, "emb": emb_str, "model": model, "norm": norm},
            )
            if i % DB_BATCH_SIZE == 0:
                db.commit()
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise


def upsert_dense_vectors(
    db: Session,
    chunk_ids: list[uuid.UUID],
    embeddings_as_pgvector_str: list[str],
    norms: list[float],
    model: str,
) -> None:
    """
    Safe for RESUME: upsert by chunk_id.
    FIX: use CAST(:emb AS vector) (NOT :emb::vector).
    """
    if not (len(chunk_ids) == len(embeddings_as_pgvector_str) == len(norms)):
        raise ValueError("upsert_dense_vectors: input lists must have same length")

    try:
        for i, (cid, emb_str, norm) in enumerate(zip(chunk_ids, embeddings_as_pgvector_str, norms), start=1):
            db.execute(
                sql(
                    """
                    INSERT INTO chunk_dense_vectors (chunk_id, embedding, model, norm)
                    VALUES (:cid, CAST(:emb AS vector), :model, :norm)
                    ON CONFLICT (chunk_id) DO UPDATE
                      SET embedding  = EXCLUDED.embedding,
                          model      = EXCLUDED.model,
                          norm       = EXCLUDED.norm,
                          created_at = now()
                    """
                ),
                {"cid": cid, "emb": emb_str, "model": model, "norm": norm},
            )
            if i % DB_BATCH_SIZE == 0:
                db.commit()
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise


# =========================
# Compressed vectors
# =========================
def insert_compressed_vectors(
    db: Session,
    chunk_ids: list[uuid.UUID],
    bytes_list: list[bytes],
    scheme: str,
    model: str,
) -> None:
    if len(chunk_ids) != len(bytes_list):
        raise ValueError("insert_compressed_vectors: input lists must have same length")

    try:
        for i, (cid, b) in enumerate(zip(chunk_ids, bytes_list), start=1):
            db.add(
                CompressedVec(
                    chunk_id=cid,
                    scheme=scheme,
                    codebook_id=None,
                    bytes=b,
                    model=model,
                )
            )
            if i % DB_BATCH_SIZE == 0:
                db.commit()
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise


def upsert_compressed_vectors(
    db: Session,
    chunk_ids: list[uuid.UUID],
    bytes_list: list[bytes],
    scheme: str,
    model: str,
) -> None:
    if len(chunk_ids) != len(bytes_list):
        raise ValueError("upsert_compressed_vectors: input lists must have same length")

    try:
        for i, (cid, b) in enumerate(zip(chunk_ids, bytes_list), start=1):
            db.execute(
                sql(
                    """
                    INSERT INTO chunk_compressed_vectors (chunk_id, scheme, codebook_id, bytes, model)
                    VALUES (:cid, :scheme, NULL, :bytes, :model)
                    ON CONFLICT (chunk_id) DO UPDATE
                      SET scheme    = EXCLUDED.scheme,
                          bytes     = EXCLUDED.bytes,
                          model     = EXCLUDED.model,
                          created_at = now()
                    """
                ),
                {"cid": cid, "scheme": scheme, "bytes": b, "model": model},
            )
            if i % DB_BATCH_SIZE == 0:
                db.commit()
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise


# =========================
# SPLADE vectors
# =========================
def insert_splade_vectors(
    db: Session,
    chunk_ids: list[uuid.UUID],
    weights_list: list[dict[str, float]],
    model: str,
) -> None:
    if len(chunk_ids) != len(weights_list):
        raise ValueError("insert_splade_vectors: input lists must have same length")

    try:
        for i, (cid, weights) in enumerate(zip(chunk_ids, weights_list), start=1):
            db.execute(
                sql(
                    """
                    INSERT INTO chunk_splade_vectors (chunk_id, model, weights)
                    VALUES (:cid, :model, CAST(:weights AS jsonb))
                    """
                ),
                {
                    "cid": cid,
                    "model": model,
                    "weights": json.dumps(weights),  # ✅ key fix
                },
            )
            if i % DB_BATCH_SIZE == 0:
                db.commit()
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise


def upsert_splade_vectors(
    db: Session,
    chunk_ids: list[uuid.UUID],
    weights_list: list[dict[str, float]],
    model: str,
) -> None:
    if len(chunk_ids) != len(weights_list):
        raise ValueError("upsert_splade_vectors: input lists must have same length")

    try:
        for i, (cid, weights) in enumerate(zip(chunk_ids, weights_list), start=1):
            db.execute(
                sql(
                    """
                    INSERT INTO chunk_splade_vectors (chunk_id, model, weights)
                    VALUES (:cid, :model, CAST(:weights AS jsonb))
                    ON CONFLICT (chunk_id) DO UPDATE
                      SET model      = EXCLUDED.model,
                          weights    = EXCLUDED.weights,
                          created_at = now()
                    """
                ),
                {
                    "cid": cid,
                    "model": model,
                    "weights": json.dumps(weights),  # ✅ key fix
                },
            )
            if i % DB_BATCH_SIZE == 0:
                db.commit()
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise

# =========================
# Summary helpers
# =========================
def get_processing_summary(db: Session, file_id: uuid.UUID) -> dict[str, int]:
    row = db.execute(
        sql(
            """
            SELECT
              (SELECT COUNT(*) FROM chunks WHERE file_id=:fid) AS chunks,
              (SELECT COUNT(*)
                 FROM chunk_dense_vectors dv
                 JOIN chunks c ON c.id = dv.chunk_id
                WHERE c.file_id=:fid) AS dense,
              (SELECT COUNT(*)
                 FROM chunk_compressed_vectors cv
                 JOIN chunks c ON c.id = cv.chunk_id
                WHERE c.file_id=:fid) AS compressed,
              (SELECT COUNT(*)
                 FROM chunk_splade_vectors sv
                 JOIN chunks c ON c.id = sv.chunk_id
                WHERE c.file_id=:fid) AS splade
            """
        ),
        {"fid": file_id},
    ).mappings().first()

    if not row:
        return {"chunks": 0, "dense": 0, "compressed": 0, "splade": 0}

    return {k: int(row[k]) for k in row.keys()}


def is_fully_processed(summary: dict[str, int], enable_splade: bool) -> bool:
    if summary["chunks"] <= 0:
        return False
    if summary["dense"] <= 0:
        return False
    if summary["compressed"] <= 0:
        return False
    if enable_splade and summary["splade"] <= 0:
        return False
    return True
