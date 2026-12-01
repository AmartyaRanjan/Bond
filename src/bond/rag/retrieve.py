from __future__ import annotations

import asyncio
from collections.abc import Sequence

from bond.errors import BondError
from bond.protocols import Embedder, VectorStore
from bond.rag.rerank import Reranker
from bond.similarity import cosine, scores
from bond.types import Chunk, Evidence


def chunk_to_evidence(c: Chunk, score: float | None) -> Evidence:
    md = c.metadata or {}
    return Evidence(document_id=c.document_id, text=c.text, chunk_id=c.id, score=score,
                    source=str(md.get("source", c.document_id)), locator={k: v for k, v in md.items() if k in ("page", "start", "end")})


def _key(e: Evidence) -> str:
    return e.chunk_id or e.text


def rrf(rankings: Sequence[Sequence[Evidence]], k: int = 60) -> list[Evidence]:
    """Reciprocal-rank fusion: score = sum 1/(k + rank). Scale-free, so it can fuse cosine with BM25."""
    sc: dict[str, float] = {}
    best: dict[str, Evidence] = {}
    for ranking in rankings:
        for rank, e in enumerate(ranking):
            sc[_key(e)] = sc.get(_key(e), 0.0) + 1.0 / (k + rank + 1)
            best.setdefault(_key(e), e)
    return [best[x] for x in sorted(sc, key=sc.__getitem__, reverse=True)]


def weighted_fusion(rankings: Sequence[Sequence[Evidence]], weights: Sequence[float]) -> list[Evidence]:
    """Min-max normalise each list's scores to [0,1], then take the weighted sum."""
    sc: dict[str, float] = {}
    best: dict[str, Evidence] = {}
    for ranking, w in zip(rankings, weights):
        vals = [e.score or 0.0 for e in ranking]
        lo, hi = (min(vals), max(vals)) if vals else (0.0, 0.0)
        for e, v in zip(ranking, vals):
            sc[_key(e)] = sc.get(_key(e), 0.0) + w * ((v - lo) / (hi - lo) if hi > lo else 1.0)
            best.setdefault(_key(e), e)
    return [best[x] for x in sorted(sc, key=sc.__getitem__, reverse=True)]


def mmr(query_vec: Sequence[float], cand_vecs: Sequence[Sequence[float]], k: int, lam: float = 0.7) -> list[int]:
    """Maximal Marginal Relevance: pick indices balancing relevance (lam) against redundancy (1-lam)."""
    rel = scores(query_vec, cand_vecs, "cosine")
    chosen: list[int] = []
    rest = list(range(len(cand_vecs)))
    while rest and len(chosen) < k:
        def value(i):
            red = max((cosine(cand_vecs[i], cand_vecs[j]) for j in chosen), default=0.0)
            return lam * float(rel[i]) - (1 - lam) * red
        nxt = max(rest, key=value)
        chosen.append(nxt)
        rest.remove(nxt)
    return chosen


class Retriever:
    """mode: "vector" (cosine/ANN), "lexical" (BM25) or "hybrid" (both, fused by `fusion`="rrf"|"weighted").
    Optional MMR diversification and a reranker run after fusion. Lexical/hybrid need a store with `text_query`,
    or pass `lexical=` another object that has it."""
    def __init__(self, store: VectorStore, embedder: Embedder, k: int = 5, min_score: float | None = None, *,
                 mode: str = "vector", fusion: str = "rrf", weights: tuple[float, float] = (0.5, 0.5),
                 mmr_lambda: float | None = None, reranker: Reranker | None = None, lexical=None, candidates: int | None = None):
        if mode not in ("vector", "lexical", "hybrid") or fusion not in ("rrf", "weighted"):
            raise ValueError("bad mode/fusion")
        self.store, self.embedder, self.k, self.min_score = store, embedder, k, min_score
        self.mode, self.fusion, self.weights, self.mmr_lambda, self.reranker = mode, fusion, weights, mmr_lambda, reranker
        self.lexical = lexical or store
        self.candidates = candidates
        if mode != "vector" and not hasattr(self.lexical, "text_query"):
            raise BondError("lexical/hybrid mode needs a store (or `lexical=`) providing text_query()")

    async def _vector(self, q: str, n: int, docs) -> list[Evidence]:
        v = (await self.embedder.embed([q]))[0]
        return [chunk_to_evidence(c, s) for c, s in await self.store.query(v, n, document_ids=docs)
                if self.min_score is None or s >= self.min_score]

    async def _lexical(self, q: str, n: int, docs) -> list[Evidence]:
        return [chunk_to_evidence(c, s) for c, s in await self.lexical.text_query(q, n, document_ids=docs)]

    async def _one(self, q: str, n: int, docs) -> list[Evidence]:
        if self.mode == "vector":
            return await self._vector(q, n, docs)
        if self.mode == "lexical":
            return await self._lexical(q, n, docs)
        v, l = await asyncio.gather(self._vector(q, n, docs), self._lexical(q, n, docs))
        return rrf([v, l]) if self.fusion == "rrf" else weighted_fusion([v, l], self.weights)

    async def retrieve(self, queries: str | Sequence[str], *, k: int | None = None,
                       document_ids: Sequence[str] | None = None) -> list[Evidence]:
        qs = [queries] if isinstance(queries, str) else list(queries)
        k = k or self.k
        n = self.candidates or (k * 3 if (self.mmr_lambda is not None or self.reranker) else k)
        lists = await asyncio.gather(*(self._one(q, n, document_ids) for q in qs))
        fused = lists[0] if len(lists) == 1 else rrf(lists)
        if self.reranker and fused:
            fused = await self.reranker.rerank(qs[0], fused, len(fused))
        if self.mmr_lambda is not None and len(fused) > 1:
            vecs = await self.embedder.embed([qs[0]] + [e.text for e in fused])
            fused = [fused[i] for i in mmr(vecs[0], vecs[1:], k, self.mmr_lambda)]
        return fused[:k]
