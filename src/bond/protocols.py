"""The four seams. Anything with these methods plugs in: no base classes required."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from bond.types import Chunk, Evidence


@runtime_checkable
class Embedder(Protocol):
    dim: int
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@runtime_checkable
class LLM(Protocol):
    async def complete(self, prompt: str, *, system: str | None = None) -> str: ...


@runtime_checkable
class VectorStore(Protocol):
    async def upsert(self, chunks: Sequence[Chunk]) -> None:
        """Chunks must carry embeddings."""
    async def query(self, vector: Sequence[float], k: int = 5, *,
                    document_ids: Sequence[str] | None = None) -> list[tuple[Chunk, float]]:
        """Highest score first; score is cosine similarity in [-1, 1]."""
    async def delete(self, document_ids: Sequence[str]) -> None: ...
    async def count(self) -> int: ...
    async def close(self) -> None: ...


@runtime_checkable
class WebSearch(Protocol):
    async def search(self, query: str, k: int = 5) -> list[Evidence]: ...
