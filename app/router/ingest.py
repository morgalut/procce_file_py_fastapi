# repo/app/router/ingest.py
import hashlib
import logging
import uuid
from fastapi import APIRouter, UploadFile, File as UpFile, Depends, HTTPException
from sqlalchemy.orm import Session

from ..core.config import settings
from ..db.session import get_db
from ..db import crud
from ..timing import stage_timer

from ..pipeline.parsers import ParserRouter
from ..pipeline.chunkers import TextChunker, TableAwareChunker, ChunkerRouter
from ..pipeline.vectors import DenseVectorProcessor, CompressedVectorProcessor, SpladeVectorProcessor
from ..pipeline.rating import rate_file

router = APIRouter(tags=["ingest"])

# ---- logging setup ----
logger = logging.getLogger("ingest")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

# tune progress frequency for big files
PROGRESS_EVERY_CHUNK = 200
PROGRESS_EVERY_COMPRESS = 400
PROGRESS_EVERY_SPARSE = 200


def safe_filename(name: str | None) -> str:
    if not name:
        return "upload.bin"
    return name.replace("\x00", "").strip()[:300]


def _log(req_id: str, msg: str):
    logger.info(f"[{req_id}] {msg}")


def _pgvector_str(vec) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec.tolist()) + "]"


def _maybe_heal_rating(req_id: str, db: Session, file_id: uuid.UUID, filename: str, size_bytes: int, summary: dict) -> float:
    """
    If vectors are fully present but rating is 0, compute rating once and persist it.
    Returns the final rating (existing or newly computed).
    """
    # Load rating from DB (avoid stale ORM state)
    current_rating = crud.get_file_rating(db, file_id)
    if current_rating is None:
        return 0.0

    if crud.is_fully_processed(summary, settings.enable_splade) and float(current_rating) == 0.0:
        _log(req_id, "Rating is 0 but file is fully processed -> heal rating once")
        chunk_rows = crud.get_file_chunk_texts(db, file_id, settings.max_chunks_per_file)
        total_chars = sum(len(txt) for (_cid, txt) in chunk_rows)

        with stage_timer() as t:
            score, reason = rate_file(
                filename=filename,
                size_bytes=size_bytes,
                chunk_count=int(summary.get("chunks", 0)),
                total_text_chars=total_chars,
                timings_ms={},  # no timings on duplicate path
            )
            crud.update_file_rating(db, file_id, score, reason)

        _log(req_id, f"Healed rating ✅ | score={score:.2f} | duration_ms={t['duration_ms']}")
        crud.add_timing(db, file_id, "rating", t["duration_ms"], {"healed": True, "method": "heuristic-v1"})
        return float(score)

    return float(current_rating)


@router.post("/ingest")
async def ingest(file: UploadFile = UpFile(...), db: Session = Depends(get_db)):
    req_id = str(uuid.uuid4())[:8]
    filename = safe_filename(file.filename)
    mime_type = file.content_type or "unknown"

    _log(req_id, f"START ingest | filename={filename} | mime={mime_type}")

    # ---- read bytes ----
    _log(req_id, "Step: reading upload bytes...")
    raw = await file.read()

    if not raw:
        _log(req_id, "ERROR empty file")
        raise HTTPException(400, "Empty file")

    size_bytes = len(raw)
    _log(req_id, f"Step: file size={size_bytes:,} bytes")

    if size_bytes > settings.max_file_size_bytes:
        _log(req_id, f"REJECT 413 | size={size_bytes:,} > max={settings.max_file_size_bytes:,}")
        raise HTTPException(413, f"File too large. Max allowed is {settings.max_file_size_mb} MB.")

    # ---- sha256 ----
    _log(req_id, "Step: computing sha256...")
    sha = hashlib.sha256(raw).hexdigest()
    _log(req_id, f"Step: sha256={sha[:12]}...")

    timings: dict[str, int] = {}

    # =========================================================
    # DEDUP / RESUME LOGIC
    # =========================================================
    _log(req_id, "Step: dedup check in DB (files.sha256)...")
    existing = crud.get_file_by_sha(db, sha)
    if existing:
        file_id = existing.id
        summary = crud.get_processing_summary(db, file_id)

        # Fully done? -> duplicate (but heal rating if needed)
        if crud.is_fully_processed(summary, settings.enable_splade):
            rating = _maybe_heal_rating(
                req_id=req_id,
                db=db,
                file_id=file_id,
                filename=existing.filename,
                size_bytes=int(existing.size_bytes or size_bytes),
                summary=summary,
            )
            _log(req_id, f"DUPLICATE (fully processed) | file_id={file_id} | rating={rating:.2f} | summary={summary}")
            return {"file_id": str(file_id), "status": "duplicate", "rating": rating, "summary": summary}

        # Not done -> RESUME
        _log(req_id, f"RESUME processing | file_id={file_id} | rating={float(existing.rating)} | summary={summary}")

        # Load existing chunks for resume
        _log(req_id, f"DB: loading chunks for resume | limit={settings.max_chunks_per_file} ...")
        chunk_rows = crud.get_file_chunk_texts(db, file_id, settings.max_chunks_per_file)
        if not chunk_rows:
            _log(req_id, "RESUME failed: file exists but has 0 chunks -> cannot continue")
            raise HTTPException(409, "File exists but has no chunks. Delete it and re-ingest.")

        chunk_ids = [cid for (cid, _txt) in chunk_rows]
        chunk_texts = [txt for (_cid, txt) in chunk_rows]
        total_chars = sum(len(t) for t in chunk_texts)

        _log(req_id, f"RESUME: loaded chunks={len(chunk_ids)} | total_chars={total_chars:,}")

        # =============== [dense] resume only if missing ===============
        if summary["dense"] <= 0:
            _log(req_id, f"Stage: dense (RESUME) | model={settings.dense_model} | dim={settings.embedding_dim}")
            dense = DenseVectorProcessor(settings.dense_model, settings.embedding_dim)

            emb_strs: list[str] = []
            norms: list[float] = []
            with stage_timer() as t:
                for i, txt in enumerate(chunk_texts, start=1):
                    emb = dense.encode(txt)
                    norm = float((emb ** 2).sum() ** 0.5)
                    emb_strs.append(_pgvector_str(emb))
                    norms.append(norm)
                    if i % PROGRESS_EVERY_CHUNK == 0:
                        _log(req_id, f"Stage: dense progress | {i}/{len(chunk_texts)}")
                crud.upsert_dense_vectors(db, chunk_ids, emb_strs, norms, settings.dense_model)

            timings["dense"] = t["duration_ms"]
            _log(req_id, f"Stage: dense done (RESUME) | duration_ms={t['duration_ms']}")
            crud.add_timing(db, file_id, "dense", t["duration_ms"], {"resume": True, "model": settings.dense_model, "dim": settings.embedding_dim})
        else:
            _log(req_id, f"Stage: dense already present (skip) | dense={summary['dense']}")

        # =============== [compress] resume only if missing ===============
        if summary["compressed"] <= 0:
            _log(req_id, f"Stage: compress (RESUME) | scheme={settings.compress_scheme}")
            comp = CompressedVectorProcessor(settings.dense_model, settings.embedding_dim, scheme=settings.compress_scheme)

            bytes_list: list[bytes] = []
            with stage_timer() as t:
                for i, txt in enumerate(chunk_texts, start=1):
                    bytes_list.append(comp.encode(txt))
                    if i % PROGRESS_EVERY_COMPRESS == 0:
                        _log(req_id, f"Stage: compress progress | {i}/{len(chunk_texts)}")
                crud.upsert_compressed_vectors(db, chunk_ids, bytes_list, settings.compress_scheme, settings.dense_model)

            timings["compress"] = t["duration_ms"]
            _log(req_id, f"Stage: compress done (RESUME) | duration_ms={t['duration_ms']}")
            crud.add_timing(db, file_id, "compress", t["duration_ms"], {"resume": True, "scheme": settings.compress_scheme})
        else:
            _log(req_id, f"Stage: compress already present (skip) | compressed={summary['compressed']}")

        # =============== [splade] resume only if enabled and missing ===============
        if settings.enable_splade:
            if summary["splade"] <= 0:
                _log(req_id, f"Stage: splade (RESUME) | model={settings.splade_model}")
                splade = SpladeVectorProcessor(settings.splade_model)

                weights_list: list[dict[str, float]] = []
                with stage_timer() as t:
                    for i, txt in enumerate(chunk_texts, start=1):
                        weights_list.append(splade.encode(txt))
                        if i % PROGRESS_EVERY_SPARSE == 0:
                            _log(req_id, f"Stage: splade progress | {i}/{len(chunk_texts)}")
                    crud.upsert_splade_vectors(db, chunk_ids, weights_list, settings.splade_model)

                timings["splade"] = t["duration_ms"]
                _log(req_id, f"Stage: splade done (RESUME) | duration_ms={t['duration_ms']}")
                crud.add_timing(db, file_id, "splade", t["duration_ms"], {"resume": True, "model": settings.splade_model})
            else:
                _log(req_id, f"Stage: splade already present (skip) | splade={summary['splade']}")
        else:
            _log(req_id, "Stage: splade disabled (skip)")
            timings["splade"] = 0

        # Refresh summary after resume
        new_summary = crud.get_processing_summary(db, file_id)

        # Always set rating after resume; also acts as a final heal
        _log(req_id, "Stage: rating (RESUME)...")
        with stage_timer() as t:
            score, reason = rate_file(
                filename=filename,
                size_bytes=size_bytes,
                chunk_count=int(new_summary.get("chunks", len(chunk_texts))),
                total_text_chars=total_chars,
                timings_ms=timings,
            )
            crud.update_file_rating(db, file_id, score, reason)

        timings["rating"] = t["duration_ms"]
        _log(req_id, f"Stage: rating done (RESUME) | score={score:.2f} | duration_ms={t['duration_ms']}")
        crud.add_timing(db, file_id, "rating", t["duration_ms"], {"resume": True, "method": "heuristic-v1"})

        _log(req_id, f"RESUME DONE ✅ | file_id={file_id} | rating={score:.2f} | summary={new_summary}")

        return {"file_id": str(file_id), "status": "resumed", "rating": float(score), "timings_ms": timings, "summary": new_summary}

    # =========================================================
    # NEW FILE PIPELINE
    # =========================================================
    file_id = uuid.uuid4()
    _log(req_id, f"Step: new file_id={file_id}")

    _log(req_id, "DB: insert files row...")
    crud.create_file(
        db=db,
        file_id=file_id,
        filename=filename,
        mime_type=mime_type,
        size_bytes=size_bytes,
        sha256=sha,
        meta={
            "source": "upload",
            "enable_splade": settings.enable_splade,
            "chunk_config": {
                "text_target_chars": settings.text_chunk_target,
                "text_overlap_chars": settings.text_chunk_overlap,
                "table_rows_per_chunk": settings.table_rows_per_chunk,
            },
            "request_id": req_id,
        },
    )
    _log(req_id, "DB: files row inserted ✅")

    # =========================
    # [parse]
    # =========================
    _log(req_id, "Stage: parse (ParserRouter.pick)...")
    parser = ParserRouter().pick(filename, mime_type)
    _log(req_id, f"Stage: parse using parser={parser.__class__.__name__}")

    with stage_timer() as t:
        docs = parser.parse(raw, filename, mime_type)
    timings["parse"] = t["duration_ms"]
    _log(req_id, f"Stage: parse done | docs={len(docs)} | duration_ms={t['duration_ms']}")
    crud.add_timing(db, file_id, "parse", t["duration_ms"], {"parser": parser.__class__.__name__, "mime": mime_type})

    # =========================
    # [chunk]
    # =========================
    _log(req_id, "Stage: chunk (ChunkerRouter.pick)...")
    chunker = ChunkerRouter().pick(docs)

    if isinstance(chunker, TextChunker):
        chunker = TextChunker(target_chars=settings.text_chunk_target, overlap_chars=settings.text_chunk_overlap)
    elif isinstance(chunker, TableAwareChunker):
        chunker = TableAwareChunker(rows_per_chunk=settings.table_rows_per_chunk)

    _log(req_id, f"Stage: chunk using chunker={chunker.__class__.__name__}")

    chunks: list[tuple[str, dict]] = []
    total_chars = 0
    with stage_timer() as t:
        for text_chunk, meta in chunker.chunk(docs):
            if not text_chunk or not text_chunk.strip():
                continue
            chunks.append((text_chunk, meta))
            total_chars += len(text_chunk)

            if len(chunks) % PROGRESS_EVERY_CHUNK == 0:
                _log(req_id, f"Stage: chunk progress | chunks={len(chunks)}")

            if len(chunks) >= settings.max_chunks_per_file:
                _log(req_id, f"Stage: chunk hit MAX_CHUNKS_PER_FILE={settings.max_chunks_per_file}")
                break

    timings["chunk"] = t["duration_ms"]
    _log(req_id, f"Stage: chunk done | chunks={len(chunks)} | total_chars={total_chars:,} | duration_ms={t['duration_ms']}")
    crud.add_timing(db, file_id, "chunk", t["duration_ms"], {"chunker": chunker.__class__.__name__, "chunks_produced": len(chunks), "max_chunks_limit": settings.max_chunks_per_file})

    if not chunks:
        _log(req_id, "No chunks produced -> rating + return")
        score, reason = rate_file(filename, size_bytes, 0, 0, timings)
        crud.update_file_rating(db, file_id, score, reason)
        return {"file_id": str(file_id), "chunks_count": 0, "rating": float(score), "timings_ms": timings}

    # =========================
    # INSERT chunks
    # =========================
    _log(req_id, "DB: inserting chunks...")
    chunk_ids = crud.insert_chunks(db, file_id, chunks)
    _log(req_id, f"DB: chunks inserted ✅ | count={len(chunk_ids)}")
    _log(req_id, "DB: lexical index ready (tsvector GENERATED + GIN) ✅")

    # =========================
    # [dense]
    # =========================
    _log(req_id, f"Stage: dense embeddings | model={settings.dense_model} | dim={settings.embedding_dim}")
    dense = DenseVectorProcessor(settings.dense_model, settings.embedding_dim)

    emb_strs: list[str] = []
    norms: list[float] = []
    with stage_timer() as t:
        for i, (txt, _meta) in enumerate(chunks, start=1):
            emb = dense.encode(txt)
            norms.append(float((emb ** 2).sum() ** 0.5))
            emb_strs.append(_pgvector_str(emb))
            if i % PROGRESS_EVERY_CHUNK == 0:
                _log(req_id, f"Stage: dense progress | {i}/{len(chunks)}")
        crud.insert_dense_vectors(db, chunk_ids, emb_strs, norms, settings.dense_model)

    timings["dense"] = t["duration_ms"]
    _log(req_id, f"Stage: dense done | vectors={len(chunks)} | duration_ms={t['duration_ms']}")
    crud.add_timing(db, file_id, "dense", t["duration_ms"], {"model": settings.dense_model, "dim": settings.embedding_dim})

    # =========================
    # [compress]
    # =========================
    _log(req_id, f"Stage: compress | scheme={settings.compress_scheme}")
    comp = CompressedVectorProcessor(settings.dense_model, settings.embedding_dim, scheme=settings.compress_scheme)

    bytes_list: list[bytes] = []
    with stage_timer() as t:
        for i, (txt, _meta) in enumerate(chunks, start=1):
            bytes_list.append(comp.encode(txt))
            if i % PROGRESS_EVERY_COMPRESS == 0:
                _log(req_id, f"Stage: compress progress | {i}/{len(chunks)}")
        crud.insert_compressed_vectors(db, chunk_ids, bytes_list, settings.compress_scheme, settings.dense_model)

    timings["compress"] = t["duration_ms"]
    _log(req_id, f"Stage: compress done | vectors={len(chunks)} | duration_ms={t['duration_ms']}")
    crud.add_timing(db, file_id, "compress", t["duration_ms"], {"scheme": settings.compress_scheme})

    # =========================
    # [splade]
    # =========================
    if settings.enable_splade:
        _log(req_id, f"Stage: splade | model={settings.splade_model}")
        splade = SpladeVectorProcessor(settings.splade_model)

        weights_list: list[dict[str, float]] = []
        with stage_timer() as t:
            for i, (txt, _meta) in enumerate(chunks, start=1):
                weights_list.append(splade.encode(txt))
                if i % PROGRESS_EVERY_SPARSE == 0:
                    _log(req_id, f"Stage: splade progress | {i}/{len(chunks)}")
            crud.insert_splade_vectors(db, chunk_ids, weights_list, settings.splade_model)

        timings["splade"] = t["duration_ms"]
        _log(req_id, f"Stage: splade done | rows={len(chunks)} | duration_ms={t['duration_ms']}")
        crud.add_timing(db, file_id, "splade", t["duration_ms"], {"model": settings.splade_model})
    else:
        timings["splade"] = 0
        _log(req_id, "Stage: splade skipped (ENABLE_SPLADE=false)")
        crud.add_timing(db, file_id, "splade", 0, {"skipped": True})

    # =========================
    # [rating]
    # =========================
    _log(req_id, "Stage: rating...")
    with stage_timer() as t:
        score, reason = rate_file(filename, size_bytes, len(chunks), total_chars, timings)
        crud.update_file_rating(db, file_id, score, reason)

    timings["rating"] = t["duration_ms"]
    _log(req_id, f"Stage: rating done | score={score:.2f} | duration_ms={t['duration_ms']}")
    crud.add_timing(db, file_id, "rating", t["duration_ms"], {"method": "heuristic-v1"})

    summary = crud.get_processing_summary(db, file_id)
    _log(req_id, f"DONE ✅ file_id={file_id} | chunks={len(chunks)} | rating={score:.2f} | summary={summary} | timings={timings}")

    return {
        "file_id": str(file_id),
        "chunks_count": len(chunks),
        "rating": float(score),
        "timings_ms": timings,
        "summary": summary,
        "stored": {
            "lexical": True,
            "dense": summary["dense"],
            "compressed": summary["compressed"],
            "splade": summary["splade"] if settings.enable_splade else 0,
        },
    }
