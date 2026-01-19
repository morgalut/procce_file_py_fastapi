from __future__ import annotations
from .base import Chunker, ParsedDoc

class TextChunker(Chunker):
    def __init__(self, target_chars: int = 1200, overlap_chars: int = 150):
        self.target = max(200, target_chars)
        self.overlap = max(0, min(overlap_chars, self.target - 1))

    def chunk(self, docs: list[ParsedDoc]):
        for d in docs:
            t = (d.text or "").strip()
            if not t:
                continue
            i = 0
            k = 0
            while i < len(t):
                j = min(len(t), i + self.target)
                chunk_text = t[i:j]
                yield chunk_text, {**d.meta, "chunker": "text", "chunk_index": k, "start": i, "end": j}
                k += 1
                if j >= len(t):
                    break
                i = max(j - self.overlap, i + 1)

class TableAwareChunker(Chunker):
    """
    Assumes docs.text is CSV-like.
    Strategy: keep header row, then chunk N data rows at a time.
    """
    def __init__(self, rows_per_chunk: int = 50):
        self.rows_per_chunk = max(5, rows_per_chunk)

    def chunk(self, docs: list[ParsedDoc]):
        for d in docs:
            lines = [ln for ln in (d.text or "").splitlines() if ln.strip()]
            if len(lines) <= 1:
                continue
            header = lines[0]
            data = lines[1:]
            k = 0
            for start in range(0, len(data), self.rows_per_chunk):
                block = data[start:start + self.rows_per_chunk]
                text = "\n".join([header] + block)
                meta = {
                    **d.meta,
                    "chunker": "table_aware",
                    "chunk_index": k,
                    "row_range": [start + 1, min(len(data), start + self.rows_per_chunk)]
                }
                yield text, meta
                k += 1

class ChunkerRouter:
    def pick(self, docs: list[ParsedDoc]) -> Chunker:
        # If any doc is CSV/XLSX, use table-aware chunker
        if any(d.meta.get("type") in ("csv", "xlsx") for d in docs):
            return TableAwareChunker(rows_per_chunk=50)
        return TextChunker(target_chars=1200, overlap_chars=150)
