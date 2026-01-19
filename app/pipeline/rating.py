import math

def rate_file(filename: str, size_bytes: int, chunk_count: int, total_text_chars: int, timings_ms: dict) -> tuple[float, dict]:
    reason = {}
    score = 0.0

    if total_text_chars > 5000:
        score += 45
        reason["content"] = "high text coverage"
    elif total_text_chars > 800:
        score += 30
        reason["content"] = "medium text coverage"
    elif total_text_chars > 50:
        score += 10
        reason["content"] = "low text coverage"
    else:
        score += 2
        reason["content"] = "almost empty"

    if chunk_count >= 10:
        score += 20
        reason["chunking"] = "many chunks"
    elif chunk_count >= 2:
        score += 12
        reason["chunking"] = "some chunks"
    elif chunk_count == 1:
        score += 6
        reason["chunking"] = "single chunk"
    else:
        score += 0
        reason["chunking"] = "no chunks"

    if size_bytes < 50_000_000:
        score += 10
        reason["size"] = "reasonable"
    else:
        score += 3
        reason["size"] = "very large"

    total_ms = int(sum(timings_ms.values())) if timings_ms else 0
    if total_ms > 0:
        perf = 1 / (1 + math.log10(1 + total_ms))
        score += 25 * perf
        reason["performance"] = {"total_ms": total_ms, "perf_factor": perf}

    score = max(0.0, min(100.0, score))
    reason["final"] = score
    return score, reason
