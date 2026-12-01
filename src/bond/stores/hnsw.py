"""Pure-numpy HNSW (Malkov & Yashunin) for cosine similarity. Used by MemoryStore and SQLiteStore, and as
the reference index to compare managed backends against. Not thread-safe; callers serialise writes."""
from __future__ import annotations

import heapq
import math
import random

import numpy as np


class HNSWIndex:
    def __init__(self, dim: int, M: int = 16, ef_construction: int = 200, ef_search: int = 50, seed: int = 0):
        self.dim, self.M, self.M0 = dim, M, 2 * M
        self.ef_construction, self.ef_search = ef_construction, ef_search
        self._ml = 1.0 / math.log(max(M, 2))
        self._rng = random.Random(seed)
        self._vecs = np.zeros((0, dim), dtype=np.float32)
        self._links: list[list[list[int]]] = []  # node -> layer -> neighbours
        self._entry = -1
        self._max_level = -1
        self._deleted: set[int] = set()

    def __len__(self) -> int:
        return len(self._links) - len(self._deleted)

    def _norm(self, v) -> np.ndarray:
        a = np.asarray(v, dtype=np.float32)
        if a.shape != (self.dim,):
            raise ValueError(f"expected dim {self.dim}, got {a.shape}")
        n = np.linalg.norm(a)
        return a / n if n else a

    def _dist(self, q: np.ndarray, ids: list[int]) -> np.ndarray:
        return 1.0 - self._vecs[ids] @ q

    def _search_layer(self, q, entries: list[int], ef: int, layer: int) -> list[tuple[float, int]]:
        d0 = self._dist(q, entries)
        visited = set(entries)
        cand = [(float(d), e) for d, e in zip(d0, entries)]  # min-heap
        heapq.heapify(cand)
        best = [(-d, e) for d, e in cand]  # max-heap of results
        heapq.heapify(best)
        while cand:
            d, c = heapq.heappop(cand)
            if d > -best[0][0] and len(best) >= ef:
                break
            nbrs = [n for n in self._links[c][layer] if n not in visited] if layer < len(self._links[c]) else []
            if not nbrs:
                continue
            visited.update(nbrs)
            for dn, n in zip(self._dist(q, nbrs), nbrs):
                dn = float(dn)
                if len(best) < ef or dn < -best[0][0]:
                    heapq.heappush(cand, (dn, n))
                    heapq.heappush(best, (-dn, n))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-d, n) for d, n in best)

    def _select(self, cands: list[tuple[float, int]], m: int) -> list[int]:
        """Heuristic neighbour selection: keep a candidate only if it is closer to the query than to any kept one."""
        kept: list[int] = []
        for d, c in cands:
            if len(kept) >= m:
                break
            if all(float(self._dist(self._vecs[c], [k])[0]) > d for k in kept):
                kept.append(c)
        for d, c in cands:  # backfill so nodes are not under-connected
            if len(kept) >= m:
                break
            if c not in kept:
                kept.append(c)
        return kept

    def add(self, vector) -> int:
        q = self._norm(vector)
        node = len(self._links)
        self._vecs = np.vstack([self._vecs, q[None, :]])
        level = int(-math.log(1.0 - self._rng.random()) * self._ml)
        self._links.append([[] for _ in range(level + 1)])
        if self._entry < 0:
            self._entry, self._max_level = node, level
            return node
        ep = [self._entry]
        for layer in range(self._max_level, level, -1):
            ep = [self._search_layer(q, ep, 1, layer)[0][1]]
        for layer in range(min(level, self._max_level), -1, -1):
            found = self._search_layer(q, ep, self.ef_construction, layer)
            m = self.M0 if layer == 0 else self.M
            nbrs = self._select(found, self.M)
            self._links[node][layer] = nbrs
            for n in nbrs:
                self._links[n][layer].append(node)
                if len(self._links[n][layer]) > m:
                    dd = self._dist(self._vecs[n], self._links[n][layer])
                    ranked = sorted(zip(map(float, dd), self._links[n][layer]))
                    self._links[n][layer] = self._select(ranked, m)
            ep = [n for _, n in found]
        if level > self._max_level:
            self._entry, self._max_level = node, level
        return node

    def delete(self, node: int) -> None:
        self._deleted.add(node)  # tombstone; graph edges stay so connectivity is preserved

    def search(self, vector, k: int, ef: int | None = None) -> list[tuple[int, float]]:
        """-> [(node, cosine similarity)] best first."""
        if self._entry < 0 or len(self) == 0:
            return []
        q = self._norm(vector)
        ef = max(ef or self.ef_search, k + len(self._deleted))
        ep = [self._entry]
        for layer in range(self._max_level, 0, -1):
            ep = [self._search_layer(q, ep, 1, layer)[0][1]]
        found = self._search_layer(q, ep, ef, 0)
        return [(n, 1.0 - d) for d, n in found if n not in self._deleted][:k]

    def brute_force(self, vector, k: int) -> list[tuple[int, float]]:
        """Exact search, for recall measurement."""
        q = self._norm(vector)
        sims = self._vecs @ q
        order = [i for i in np.argsort(-sims) if int(i) not in self._deleted][:k]
        return [(int(i), float(sims[i])) for i in order]
