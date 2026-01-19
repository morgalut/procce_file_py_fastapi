from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np

class VectorProcessor(ABC):
    def __init__(self, model: str, dim: int):
        self.model = model
        self.dim = dim

    @abstractmethod
    def encode(self, text: str):
        raise NotImplementedError

class DenseVectorProcessor(VectorProcessor):
    """
    Replace this stub with a real embedding model call (OpenAI or local).
    """
    def encode(self, text: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        v = rng.normal(size=self.dim).astype(np.float32)
        n = np.linalg.norm(v) + 1e-12
        return v / n

class CompressedVectorProcessor(VectorProcessor):
    def __init__(self, model: str, dim: int, scheme: str = "int8"):
        super().__init__(model, dim)
        self.scheme = scheme

    def encode(self, text: str) -> bytes:
        dense = DenseVectorProcessor(self.model, self.dim).encode(text)
        if self.scheme == "int8":
            scale = 127.0 / (np.max(np.abs(dense)) + 1e-12)
            q = np.clip(np.round(dense * scale), -127, 127).astype(np.int8)
            return q.tobytes()
        if self.scheme == "bin":
            # sign bit packing (very compact, low quality)
            bits = (dense > 0).astype(np.uint8)
            return np.packbits(bits).tobytes()
        raise ValueError(f"Unknown scheme: {self.scheme}")

class SpladeVectorProcessor:
    """
    SPLADE produces sparse token->weight.
    This is a STUB that returns a simple lexical expansion-like map.

    If you want real SPLADE:
    - install transformers + torch
    - load a splade model and output sparse weights
    """
    def __init__(self, model: str):
        self.model = model

    def encode(self, text: str) -> dict:
        # Simple stand-in: tokenize on spaces and give small weights.
        # Replace with real SPLADE.
        tokens = [t.strip().lower() for t in text.split() if t.strip()]
        weights: dict[str, float] = {}
        for t in tokens[:500]:
            weights[t] = max(weights.get(t, 0.0), 1.0)
        # toy expansion examples (demo)
        if "car" in weights:
            weights["vehicle"] = max(weights.get("vehicle", 0.0), 0.5)
            weights["driving"] = max(weights.get("driving", 0.0), 0.2)
        return weights
