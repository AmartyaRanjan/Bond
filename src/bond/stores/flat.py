from __future__ import annotations

import numpy as np

from bond.similarity import scores


class FlatIndex:
    """Exact brute-force search. The recall=1.0 baseline; best choice below ~50k vectors. Metrics: cosine, dot, euclidean."""
    def __init__(self, dim: int, metric: str = "cosine"):
        self.dim, self.metric = dim, metric
        self._vecs = np.zeros((0, dim), dtype=np.float32)
        self._deleted: set[int] = set()

    def __len__(self) -> int:
        return len(self._vecs) - len(self._deleted)

    def add(self, vector) -> int:
        a = np.asarray(vector, dtype=np.float32)
        if a.shape != (self.dim,):
            raise ValueError(f"expected dim {self.dim}, got {a.shape}")
        self._vecs = np.vstack([self._vecs, a[None, :]])
        return len(self._vecs) - 1

    def delete(self, node: int) -> None:
        self._deleted.add(node)

    def search(self, vector, k: int, ef: int | None = None) -> list[tuple[int, float]]:
        s = scores(vector, self._vecs, self.metric)
        order = [int(i) for i in np.argsort(-s) if int(i) not in self._deleted][:k]
        return [(i, float(s[i])) for i in order]
