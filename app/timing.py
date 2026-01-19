import time
from contextlib import contextmanager

@contextmanager
def stage_timer():
    start = time.perf_counter()
    meta = {}
    try:
        yield meta
    finally:
        meta["duration_ms"] = int((time.perf_counter() - start) * 1000)
