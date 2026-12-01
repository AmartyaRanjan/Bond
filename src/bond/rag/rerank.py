from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol, runtime_checkable

from bond.errors import MissingDependency
from bond.lexical import BM25Index
from bond.types import Evidence


@runtime_checkable
class Reranker(Protocol):
    async def rerank(self, query: str, evidence: Sequence[Evidence], k: int) -> list[Evidence]: ...


class LexicalReranker:
    """Re-scores candidates with BM25 over the candidate set. Cheap, dependency-free."""
    async def rerank(self, query, evidence, k):
        sc = BM25Index().score_texts(query, [e.text for e in evidence])
        return [replace(e, score=s) for s, e in sorted(zip(sc, evidence), key=lambda x: x[0], reverse=True)][:k]


class CrossEncoderReranker:
    """sentence-transformers CrossEncoder (e.g. 'cross-encoder/ms-marco-MiniLM-L-6-v2')."""
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise MissingDependency("pip install sentence-transformers") from e
        self._m = CrossEncoder(model)

    async def rerank(self, query, evidence, k):
        import asyncio
        sc = await asyncio.to_thread(self._m.predict, [(query, e.text) for e in evidence])
        return [replace(e, score=float(s)) for s, e in sorted(zip(sc, evidence), key=lambda x: x[0], reverse=True)][:k]
