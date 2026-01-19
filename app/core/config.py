import os
from dataclasses import dataclass
from pathlib import Path


def _strip_quotes(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
        return s[1:-1]
    return s


def load_env_file(path: Path, *, override: bool = False) -> None:
    """
    Minimal .env loader:
    - supports KEY=VALUE
    - ignores empty lines and comments starting with '#'
    - does not override existing env vars unless override=True
    """
    if not path.exists() or not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = _strip_quotes(value)

        if not key:
            continue

        if override or key not in os.environ:
            os.environ[key] = value


# ---- load .env early (before reading os.getenv) ----
# Typical repo layout: repo/app/core/config.py -> repo/.env
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]  # core -> app -> repo
CANDIDATES = [
    _REPO_ROOT / ".env",         # repo/.env (your case)
    Path.cwd() / ".env",         # if running from repo root
]

for p in CANDIDATES:
    load_env_file(p, override=False)


def env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except Exception:
        return default


def env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key, str(default)).strip().lower()
    return val in ("1", "true", "yes", "y", "on")


@dataclass(frozen=True)
class Settings:
    # Embeddings
    embedding_dim: int = env_int("EMBEDDING_DIM", 1536)
    dense_model: str = os.getenv("DENSE_MODEL", "text-embedding-3-small")
    compress_scheme: str = os.getenv("COMPRESS_SCHEME", "int8")
    splade_model: str = os.getenv("SPLADE_MODEL", "splade-stub")
    enable_splade: bool = env_bool("ENABLE_SPLADE", True)

    # Chunking
    text_chunk_target: int = env_int("TEXT_CHUNK_TARGET_CHARS", 1200)
    text_chunk_overlap: int = env_int("TEXT_CHUNK_OVERLAP_CHARS", 150)
    table_rows_per_chunk: int = env_int("TABLE_ROWS_PER_CHUNK", 50)

    # Limits
    max_file_size_mb: int = env_int("MAX_FILE_SIZE_MB", 100)
    max_chunks_per_file: int = env_int("MAX_CHUNKS_PER_FILE", 5000)

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


settings = Settings()
