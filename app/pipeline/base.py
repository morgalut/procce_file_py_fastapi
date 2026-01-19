from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable

@dataclass
class ParsedDoc:
    text: str
    meta: dict  # {"page":1} or {"sheet":"A","rows":[1,50]} etc.

class Parser(ABC):
    @abstractmethod
    def parse(self, raw: bytes, filename: str, mime_type: str | None) -> list[ParsedDoc]:
        raise NotImplementedError

class Chunker(ABC):
    @abstractmethod
    def chunk(self, docs: list[ParsedDoc]) -> Iterable[tuple[str, dict]]:
        """yield (chunk_text, chunk_meta)"""
        raise NotImplementedError
