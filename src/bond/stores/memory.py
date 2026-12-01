from __future__ import annotations

import asyncio
from collections.abc import Sequence

from bond.lexical import BM25Index
from bond.stores.flat import FlatIndex
from bond.stores.hnsw import HNSWIndex
from bond.types import Chunk


class MemoryStore:
    """In-process store: vector index (`index="hnsw"` approximate or `"flat"` exact) plus a BM25 lexical index."""
    def __init__(self, dim: int, index: str = "hnsw", metric: str = "cosine", **index_kw):
        if index == "hnsw":
            if metric != "cosine":
                raise ValueError("HNSWIndex supports cosine only")
            self._index = HNSWIndex(dim, **index_kw)
        elif index == "flat":
            self._index = FlatIndex(dim, metric)
        else:
            raise ValueError(f"unknown index {index!r}")
        self._bm25 = BM25Index()
        self._chunks: dict[str, Chunk] = {}
        self._node: dict[str, int] = {}
        self._by_node: dict[int, str] = {}
        self._lock = asyncio.Lock()

    async def upsert(self, chunks: Sequence[Chunk]) -> None:
        async with self._lock:
            for c in chunks:
                if c.embedding is None:
                    raise ValueError(f"chunk {c.id} has no embedding")
                if c.id in self._node:
                    self._index.delete(self._node[c.id])
                n = self._index.add(c.embedding)
                self._node[c.id], self._by_node[n], self._chunks[c.id] = n, c.id, c
                self._bm25.add(c.id, c.text)

    async def query(self, vector, k=5, *, document_ids=None):
        allowed = set(document_ids) if document_ids is not None else None
        hits = self._index.search(vector, k if allowed is None else max(k * 10, 50))
        out = []
        for n, s in hits:
            c = self._chunks[self._by_node[n]]
            if allowed is None or c.document_id in allowed:
                out.append((c, s))
        return out[:k]

    async def text_query(self, query: str, k: int = 5, *, document_ids=None):
        """BM25 lexical search. Score is raw BM25."""
        allowed = None
        if document_ids is not None:
            ids = set(document_ids)
            allowed = {cid for cid, c in self._chunks.items() if c.document_id in ids}
        return [(self._chunks[cid], s) for cid, s in self._bm25.search(query, k, allowed)]

    async def delete(self, document_ids):
        async with self._lock:
            ids = set(document_ids)
            for cid in [i for i, c in self._chunks.items() if c.document_id in ids]:
                self._index.delete(self._node.pop(cid))
                self._bm25.delete(cid)
                del self._chunks[cid]

    async def count(self) -> int:
        return len(self._chunks)

    async def close(self) -> None:
        pass
